"""O-2 PR 1（Fact Pack 生成基盤：全体＋講座別・前週比・欠損保留・許可遷移）の単体テスト。

すべて合成テスト DB（tmp_path）上で実行し、ローカル DB やダミーデータ固有値に依存しない。
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import re

import pandas as pd
import pytest

from src.analytics.formatters import (
    fmt_float,
    fmt_int,
    fmt_jpy,
    fmt_pct,
    fmt_signed_int,
    fmt_signed_jpy,
    fmt_signed_pct,
    fmt_signed_pct_pt,
)
from src.db.repository import (
    insert_alert_history_records,
    upsert_ads_daily,
    upsert_applications_daily,
    upsert_course_master,
    upsert_ga4_daily,
)
from src.db.schema import init_db
from src.insights import (
    FACT_STATUS_OK,
    FACT_STATUS_SUSPENDED,
    OVERALL_SCOPE_KEY,
    SCOPE_OVERALL,
    SCOPE_TERM,
    SEVERITY_DANGER,
    SEVERITY_OK,
    SEVERITY_WARNING,
    build_fact_pack,
    build_overall_fact_pack,
    build_term_fact_pack,
)
from src.insights.models import (
    CATEGORY_COMPARISON,
    CATEGORY_DATA_QUALITY,
    CATEGORY_FORECAST,
    CATEGORY_FUNNEL,
    COMPARISON_WOW_7D,
    PAGE_KEY_ALERTS,
    PAGE_KEY_COMPARISON,
    PAGE_KEY_DASHBOARD,
    PAGE_KEY_FORECAST,
    PAGE_KEY_FUNNEL,
    PAGE_KEY_IMPORT,
)
from src.ui.components import formatters as ui_formatters


def _date_list(start_str: str, days: int) -> list[str]:
    base = date.fromisoformat(start_str)
    return [(base + timedelta(days=i)).isoformat() for i in range(days)]


def _seed_term_data(
    db_path: Path,
    *,
    course_id: str,
    course_name: str,
    term_id: str,
    landing_page: str,
    rec_start: str,
    rec_end: str,
    data_days: int,
    target_apps: int,
    ad_budget_jpy: int,
    daily_apps: int | dict[str, int],
    paid_sessions: int = 100,
    organic_sessions: int = 200,
    form_rate: float = 0.25,
    submit_rate: float = 0.40,
    daily_ad_cost: int = 10000,
    daily_platform_cv: float = 10.0,
    skip_apps_dates: set[str] | None = None,
    skip_ga4_dates: set[str] | None = None,
    skip_ads_dates: set[str] | None = None,
    low_submit_dates: set[str] | None = None,
    zero_form_dates: set[str] | None = None,
    apps_max_days: int | None = None,
    ga4_max_days: int | None = None,
    ads_max_days: int | None = None,
    include_ads: bool = True,
) -> None:
    """合成の 1 募集回データ（マスタ＋申込＋GA4＋広告）を DB へ投入する。"""
    init_db(db_path)
    master_df = pd.DataFrame(
        [
            {
                "course_id": course_id,
                "course_name": course_name,
                "landing_page": landing_page,
                "term_id": term_id,
                "term_name": f"{course_name} {term_id}",
                "recruitment_start": rec_start,
                "recruitment_end": rec_end,
                "course_start": rec_end,
                "target_applications": target_apps,
                "ad_budget_jpy": ad_budget_jpy,
            }
        ]
    )
    upsert_course_master(master_df, db_path)

    all_dates = _date_list(rec_start, data_days)
    skip_apps = skip_apps_dates or set()
    skip_ga4 = skip_ga4_dates or set()
    skip_ads = skip_ads_dates or set()
    low_sub = low_submit_dates or set()
    zero_form = zero_form_dates or set()

    app_rows = []
    ga4_rows = []
    ad_rows = []

    for idx, d in enumerate(all_dates):
        if (apps_max_days is None or idx < apps_max_days) and d not in skip_apps:
            apps_val = daily_apps[d] if isinstance(daily_apps, dict) else daily_apps
            app_rows.append(
                {
                    "date": d,
                    "course_id": course_id,
                    "term_id": term_id,
                    "applications": int(apps_val),
                }
            )

        if (ga4_max_days is None or idx < ga4_max_days) and d not in skip_ga4:
            cur_sub_rate = 0.05 if d in low_sub else submit_rate
            for ch, sess in (("Paid Search", paid_sessions), ("Organic Search", organic_sessions)):
                if sess <= 0:
                    continue
                fs = 0 if d in zero_form else int(round(sess * form_rate))
                sub = 0 if fs == 0 else int(round(fs * cur_sub_rate))
                ga4_rows.append(
                    {
                        "date": d,
                        "landing_page": landing_page,
                        "channel_group": ch,
                        "sessions": sess,
                        "total_users": int(sess * 0.9),
                        "new_users": int(sess * 0.7),
                        "engaged_sessions": int(sess * 0.5),
                        "form_start": fs,
                        "application_submit": sub,
                    }
                )

        if include_ads and (ads_max_days is None or idx < ads_max_days) and d not in skip_ads:
            ad_rows.append(
                {
                    "date": d,
                    "platform": "Google広告",
                    "campaign_name": f"{term_id}_search",
                    "course_id": course_id,
                    "term_id": term_id,
                    "impressions": 2000,
                    "clicks": 120,
                    "cost_jpy": daily_ad_cost,
                    "platform_conversions": daily_platform_cv,
                }
            )

    if app_rows:
        upsert_applications_daily(pd.DataFrame(app_rows), db_path)
    if ga4_rows:
        upsert_ga4_daily(pd.DataFrame(ga4_rows), db_path)
    if ad_rows:
        upsert_ads_daily(pd.DataFrame(ad_rows), db_path)


def _seed_baseline_completed_terms(db_path: Path) -> None:
    """U 字カーブ基準と O-3 シナリオ幅を有効化するための完了済み 2 募集回を投入する。"""
    _seed_term_data(
        db_path,
        course_id="C1",
        course_name="基礎講座",
        term_id="C1-2026S",
        landing_page="/lp/c1",
        rec_start="2026-01-01",
        rec_end="2026-01-30",
        data_days=30,
        target_apps=300,
        ad_budget_jpy=300000,
        daily_apps=10,
    )
    _seed_term_data(
        db_path,
        course_id="C2",
        course_name="応用講座",
        term_id="C2-2026S",
        landing_page="/lp/c2",
        rec_start="2026-02-01",
        rec_end="2026-03-02",
        data_days=30,
        target_apps=300,
        ad_budget_jpy=300000,
        daily_apps=11,
    )


def test_headless_formatters_match_ui_formatters() -> None:
    """ヘッドレス数値フォーマッタと既存 UI フォーマッタが 100% 一致する。"""
    assert fmt_int(1234.6) == ui_formatters.fmt_int(1234.6) == "1,235"
    assert fmt_signed_int(42) == ui_formatters.fmt_signed_int(42) == "+42"
    assert fmt_signed_int(-42) == ui_formatters.fmt_signed_int(-42) == "-42"
    assert fmt_jpy(12500) == ui_formatters.fmt_jpy(12500) == "¥12,500"
    assert fmt_signed_jpy(450) == ui_formatters.fmt_signed_jpy(450) == "+¥450"
    assert fmt_signed_jpy(-1200) == ui_formatters.fmt_signed_jpy(-1200) == "-¥1,200"
    assert fmt_pct(0.4844) == ui_formatters.fmt_pct(0.4844) == "48.4%"
    assert fmt_signed_pct(0.152) == ui_formatters.fmt_signed_pct(0.152) == "+15.2%"
    assert fmt_signed_pct_pt(-0.024) == ui_formatters.fmt_signed_pct_pt(-0.024) == "-2.4pt"
    assert fmt_float(0.704, 2) == ui_formatters.fmt_float(0.704, 2) == "0.70"


def test_term_fact_pack_active_delayed_and_estimate_labels(tmp_path: Path) -> None:
    """遅れ募集中講座で進捗・着地予測【推定】・入口不足【推定】・前週比・遷移許可が正しく生成される。"""
    db_path = tmp_path / "test.db"
    _seed_baseline_completed_terms(db_path)

    # 30日募集・20日経過（基準日 2026-06-20）・進捗大幅遅れ
    dates_20 = _date_list("2026-06-01", 20)
    apps_map = {d: (8 if i < 13 else 12) for i, d in enumerate(dates_20)}
    _seed_term_data(
        db_path,
        course_id="C3",
        course_name="実践講座",
        term_id="C3-2026A",
        landing_page="/lp/c3",
        rec_start="2026-06-01",
        rec_end="2026-06-30",
        data_days=20,
        target_apps=1000,
        ad_budget_jpy=500000,
        daily_apps=apps_map,
        paid_sessions=60,
        organic_sessions=90,
        daily_ad_cost=8000,
    )

    pack = build_term_fact_pack(db_path, term_id="C3-2026A", reference_date="2026-06-20")

    assert pack.scope_type == SCOPE_TERM
    assert pack.scope_key == "C3-2026A"
    assert pack.recommended_severity == SEVERITY_DANGER
    assert pack.stale_sources == ()
    assert len(pack.facts) <= 30
    assert [f.fact_id for f in pack.facts] == [f"F{i:02d}" for i in range(1, len(pack.facts) + 1)]

    # 句点なし・推定値ラベル必須・非広告チャネル CPA 禁止
    for f in pack.facts:
        assert not f.rendered_text.endswith("。")
        if f.is_estimate:
            assert "【推定" in f.rendered_text
        if f.non_ad_channel:
            assert not re.search(r"CPA\s*¥", f.rendered_text)

    # Priority 1 重要事象（遅れ・目標未達見込み）
    p1_must = [f for f in pack.facts if f.priority == 1 and f.must_mention]
    assert len(p1_must) >= 2
    assert any(f.category == CATEGORY_FORECAST and f.is_estimate for f in p1_must)
    assert any(f.category == CATEGORY_FUNNEL and f.is_estimate for f in pack.facts)

    # 許可遷移先：募集中かつ初回講座なので forecast 許可・comparison 除外・import 除外
    page_keys = {t.page_key for t in pack.allowed_transitions}
    assert PAGE_KEY_DASHBOARD in page_keys
    assert PAGE_KEY_FUNNEL in page_keys
    assert PAGE_KEY_FORECAST in page_keys
    assert PAGE_KEY_COMPARISON not in page_keys
    assert PAGE_KEY_IMPORT not in page_keys
    assert PAGE_KEY_ALERTS in page_keys  # ペース乖離アラート発報あり

    # ハッシュ決定性（同一入力で完全一致）
    pack2 = build_fact_pack(db_path, scope_type=SCOPE_TERM, scope_key="C3-2026A", reference_date="2026-06-20")
    assert pack.fact_pack_hash == pack2.fact_pack_hash
    assert len(pack.fact_pack_hash) == 16


def test_term_wow_suspends_on_short_period_missing_days_and_zero_denominator(tmp_path: Path) -> None:
    """14日未満・欠損日・分母0で 0 補完せず status='suspended' として保留される。"""
    db_path = tmp_path / "test_suspend.db"
    _seed_baseline_completed_terms(db_path)

    # 1) 14日未満（開始10日目）
    _seed_term_data(
        db_path,
        course_id="CS",
        course_name="短期講座",
        term_id="CS-2026A",
        landing_page="/lp/cs",
        rec_start="2026-06-11",
        rec_end="2026-07-10",
        data_days=10,
        target_apps=300,
        ad_budget_jpy=200000,
        daily_apps=10,
    )
    pack_short = build_term_fact_pack(db_path, term_id="CS-2026A", reference_date="2026-06-20")
    wow_suspended = [f for f in pack_short.facts if f.comparison_mode == COMPARISON_WOW_7D and f.status == FACT_STATUS_SUSPENDED]
    assert len(wow_suspended) >= 3
    assert all("14日" in (f.suspended_reason or "") for f in wow_suspended)

    # 2) 直近14日内に広告欠損日＋申込欠損日あり
    _seed_term_data(
        db_path,
        course_id="CM",
        course_name="欠損講座",
        term_id="CM-2026A",
        landing_page="/lp/cm",
        rec_start="2026-06-01",
        rec_end="2026-06-30",
        data_days=20,
        target_apps=300,
        ad_budget_jpy=200000,
        daily_apps=10,
        skip_apps_dates={"2026-06-18"},
        skip_ads_dates={"2026-06-15"},
    )
    pack_miss = build_term_fact_pack(db_path, term_id="CM-2026A", reference_date="2026-06-20")
    miss_facts = [f for f in pack_miss.facts if f.status == FACT_STATUS_SUSPENDED]
    assert any("申込実績の欠損日" in (f.suspended_reason or "") for f in miss_facts)
    assert any("広告欠損日" in (f.suspended_reason or "") for f in miss_facts)
    assert PAGE_KEY_IMPORT in {t.page_key for t in pack_miss.allowed_transitions}

    # 3) 分母0（直前7日の form_start == 0）
    prev_7 = set(_date_list("2026-06-07", 7))
    _seed_term_data(
        db_path,
        course_id="CZ",
        course_name="分母ゼロ講座",
        term_id="CZ-2026A",
        landing_page="/lp/cz",
        rec_start="2026-06-01",
        rec_end="2026-06-30",
        data_days=20,
        target_apps=300,
        ad_budget_jpy=200000,
        daily_apps=10,
        zero_form_dates=prev_7,
    )
    pack_zero = build_term_fact_pack(db_path, term_id="CZ-2026A", reference_date="2026-06-20")
    ga4_wow_facts = [f for f in pack_zero.facts if f.metric_name == "GA4 セッション・CVR 前週比（7日対比）"]
    assert len(ga4_wow_facts) == 1
    assert "②申込完了率前週比は保留" in ga4_wow_facts[0].rendered_text


def test_overall_wow_same_cohort_and_exclusion_reporting(tmp_path: Path) -> None:
    """全体前週比は両期間比較可能な同一募集回集合のみで算出し、除外講座数・理由を明記する。"""
    db_path = tmp_path / "test_overall_cohort.db"
    _seed_baseline_completed_terms(db_path)

    # A: 完全比較可能（直前7日 10件/日=70件 → 直近7日 20件/日=140件、+100.0%）
    dates_20 = _date_list("2026-06-01", 20)
    apps_a = {d: (10 if i < 13 else 20) for i, d in enumerate(dates_20)}
    _seed_term_data(
        db_path,
        course_id="CA",
        course_name="順調講座A",
        term_id="CA-2026A",
        landing_page="/lp/ca",
        rec_start="2026-06-01",
        rec_end="2026-06-30",
        data_days=20,
        target_apps=300,
        ad_budget_jpy=300000,
        daily_apps=apps_a,
        daily_ad_cost=10000,
    )
    # B: 開始10日目（14日未満で全指標から除外されるべき）
    _seed_term_data(
        db_path,
        course_id="CB",
        course_name="新規講座B",
        term_id="CB-2026A",
        landing_page="/lp/cb",
        rec_start="2026-06-11",
        rec_end="2026-07-10",
        data_days=10,
        target_apps=300,
        ad_budget_jpy=300000,
        daily_apps=50,
    )
    # C: 申込・GA4は完全比較可能（直前7日 10件/日=70件 → 直近7日 10件/日=70件）、広告のみ1日欠損
    _seed_term_data(
        db_path,
        course_id="CC",
        course_name="広告欠損講座C",
        term_id="CC-2026A",
        landing_page="/lp/cc",
        rec_start="2026-06-01",
        rec_end="2026-06-30",
        data_days=20,
        target_apps=300,
        ad_budget_jpy=300000,
        daily_apps=10,
        skip_ads_dates={"2026-06-16"},
    )

    pack = build_overall_fact_pack(db_path, reference_date="2026-06-20")
    assert pack.scope_type == SCOPE_OVERALL
    assert pack.scope_key == OVERALL_SCOPE_KEY

    # 申込前週比の同一集合は CA + CC（CB のみ除外）: prev=70+70=140, recent=140+70=210 (+70件 / +50.0%)
    meta_apps = pack.metadata["overall_wow_apps"]
    assert set(meta_apps["included_term_ids"]) == {"CA-2026A", "CC-2026A"}
    assert [e["term_id"] for e in meta_apps["excluded_terms"]] == ["CB-2026A"]

    apps_fact = next(f for f in pack.facts if f.metric_name == "全体 申込実数 前週比（7日対比）")
    assert apps_fact.status == FACT_STATUS_OK
    assert apps_fact.numeric_value == pytest.approx(210.0)
    assert "同一比較対象 2講座・除外 1講座" in apps_fact.rendered_text
    assert "+70件（+50.0%）" in apps_fact.rendered_text

    # 広告費前週比の同一集合は CA のみ（CB: 14日未満、CC: 広告欠損日で除外）
    meta_ads = pack.metadata["overall_wow_ads"]
    assert meta_ads["included_term_ids"] == ["CA-2026A"]
    assert {e["term_id"] for e in meta_ads["excluded_terms"]} == {"CB-2026A", "CC-2026A"}


def test_source_max_date_lag_suspends_dependent_metrics(tmp_path: Path) -> None:
    """広告ソースだけ基準日より古い場合、stale_sources 検知と広告前週比保留が行われる。"""
    db_path = tmp_path / "test_stale.db"
    _seed_baseline_completed_terms(db_path)

    # 申込・GA4 は 2026-06-20 まで、広告は 2026-06-18（18日分）まで
    _seed_term_data(
        db_path,
        course_id="CL",
        course_name="遅延講座",
        term_id="CL-2026A",
        landing_page="/lp/cl",
        rec_start="2026-06-01",
        rec_end="2026-06-30",
        data_days=20,
        target_apps=200,
        ad_budget_jpy=300000,
        daily_apps=10,
        ads_max_days=18,
    )

    pack = build_term_fact_pack(db_path, term_id="CL-2026A", reference_date="2026-06-20")
    assert pack.source_max_dates == {
        "applications": "2026-06-20",
        "ga4": "2026-06-20",
        "ads": "2026-06-18",
    }
    assert pack.stale_sources == ("ads",)
    assert any(
        f.category == CATEGORY_DATA_QUALITY
        and f.status == FACT_STATUS_SUSPENDED
        and f.priority == 1
        and "2026-06-18" in f.rendered_text
        for f in pack.facts
    )
    assert any(
        f.metric_name == "広告費・CPA 前週比（保留）" and f.status == FACT_STATUS_SUSPENDED
        for f in pack.facts
    )
    assert PAGE_KEY_IMPORT in {t.page_key for t in pack.allowed_transitions}

    # 過去基準日指定（2026-06-18）なら全ソース揃い扱いになり未来日（2026-06-20）が漏れない
    pack_past = build_overall_fact_pack(db_path, reference_date="2026-06-18")
    assert pack_past.source_max_dates["applications"] == "2026-06-18"
    assert pack_past.source_max_dates["ga4"] == "2026-06-18"
    assert pack_past.source_max_dates["ads"] == "2026-06-18"
    assert pack_past.stale_sources == ()


def test_ended_term_transitions_and_funnel_comparison_budget_facts(tmp_path: Path) -> None:
    """終了済み講座（前回あり・完了率低下・予算超過）で forecast 除外・comparison 許可・振り返りファクトが揃う。"""
    db_path = tmp_path / "test_ended.db"
    _seed_baseline_completed_terms(db_path)

    # C1 の 2 回目（終了済み・期間中盤に完了率急落＋予算超過）
    drop_dates = set(_date_list("2026-04-12", 5))
    _seed_term_data(
        db_path,
        course_id="C1",
        course_name="基礎講座",
        term_id="C1-2026A",
        landing_page="/lp/c1",
        rec_start="2026-04-01",
        rec_end="2026-04-30",
        data_days=30,
        target_apps=300,
        ad_budget_jpy=250000,
        daily_apps=11,
        daily_ad_cost=12000,  # 累計 360,000円（予算消化率 144.0%・予算超過）
        low_submit_dates=drop_dates,
    )

    pack = build_term_fact_pack(db_path, term_id="C1-2026A", reference_date="2026-05-10")
    assert pack.recommended_severity == SEVERITY_WARNING
    page_keys = {t.page_key for t in pack.allowed_transitions}
    assert PAGE_KEY_FORECAST not in page_keys  # 終了済み講座に着地予測は許可しない
    assert PAGE_KEY_COMPARISON in page_keys  # 同一講座の前回回（C1-2026S）あり
    assert PAGE_KEY_ALERTS not in page_keys  # 終了済みで未確認アラートも 0 件
    assert PAGE_KEY_DASHBOARD in page_keys
    assert PAGE_KEY_FUNNEL in page_keys

    assert any(f.category == CATEGORY_COMPARISON and "C1-2026S" in f.rendered_text for f in pack.facts)
    assert any(f.metric_name == "期間内最小7日間・申込完了率（②）" and f.must_mention for f in pack.facts)
    assert any(f.metric_name == "広告予算消化率" and "予算超過" in f.rendered_text for f in pack.facts)


def test_overall_fact_pack_no_active_terms_and_error_guards(tmp_path: Path) -> None:
    """募集中0件でも安全に全体 Fact Pack を生成でき、不正引数は明確な例外を送出する。"""
    db_path = tmp_path / "test_ended_only.db"
    _seed_baseline_completed_terms(db_path)

    pack = build_overall_fact_pack(db_path, reference_date="2026-05-01")
    assert pack.metadata["active_term_count"] == 0
    assert any("募集中の講座は 0件" in f.rendered_text for f in pack.facts)
    assert PAGE_KEY_FORECAST not in {t.page_key for t in pack.allowed_transitions}

    with pytest.raises(ValueError, match="見つかりません"):
        build_term_fact_pack(db_path, term_id="NON-EXISTENT", reference_date="2026-05-01")
    with pytest.raises(ValueError, match="不正な scope_type"):
        build_fact_pack(db_path, scope_type="invalid", reference_date="2026-05-01")


def test_on_track_term_without_alerts_or_issues_has_clean_severity_and_transitions(tmp_path: Path) -> None:
    """順調な募集中講座（アラートなし・欠損なし）で recommended_severity=='ok'・alerts/import が除外される。"""
    db_path = tmp_path / "test_ok.db"
    _seed_baseline_completed_terms(db_path)

    _seed_term_data(
        db_path,
        course_id="CO",
        course_name="順調講座",
        term_id="CO-2026A",
        landing_page="/lp/co",
        rec_start="2026-06-01",
        rec_end="2026-06-30",
        data_days=20,
        target_apps=250,
        ad_budget_jpy=500000,
        daily_apps=12,
        paid_sessions=200,
        organic_sessions=300,
        daily_ad_cost=8000,
    )

    pack = build_term_fact_pack(db_path, term_id="CO-2026A", reference_date="2026-06-20")
    assert pack.recommended_severity == SEVERITY_OK
    page_keys = {t.page_key for t in pack.allowed_transitions}
    assert PAGE_KEY_FORECAST in page_keys
    assert PAGE_KEY_ALERTS not in page_keys
    assert PAGE_KEY_IMPORT not in page_keys
    assert PAGE_KEY_COMPARISON not in page_keys


def test_paid_cpa_wow_spike_focus_channel_and_non_ad_exclusion(tmp_path: Path) -> None:
    """有料チャネル CPA 急騰の正確な数値算出・チャネル遷移引継ぎ・非広告チャネル CPA 対象外を検証する。"""
    db_path = tmp_path / "test_cpa_spike.db"
    _seed_baseline_completed_terms(db_path)

    # 20日分：直前7日広告費 10,000/日（GA4 submit=10/日 → CPA=¥1,000）、直近7日広告費 18,000/日（CPA=¥1,800、+¥800 / +80.0%）
    dates_20 = _date_list("2026-06-01", 20)
    init_db(db_path)
    _seed_term_data(
        db_path,
        course_id="CP",
        course_name="広告変動講座",
        term_id="CP-2026A",
        landing_page="/lp/cp",
        rec_start="2026-06-01",
        rec_end="2026-06-30",
        data_days=20,
        target_apps=250,
        ad_budget_jpy=600000,
        daily_apps=12,
        paid_sessions=100,
        organic_sessions=200,
        form_rate=0.25,
        submit_rate=0.40,
        daily_ad_cost=10000,
    )
    # 直近7日（2026-06-14〜2026-06-20）のみ広告費を 18,000円/日へ上書き
    spike_rows = [
        {
            "date": d,
            "platform": "Google広告",
            "campaign_name": "CP-2026A_search",
            "course_id": "CP",
            "term_id": "CP-2026A",
            "impressions": 2000,
            "clicks": 120,
            "cost_jpy": 18000,
            "platform_conversions": 10.0,
        }
        for d in dates_20[13:]
    ]
    upsert_ads_daily(pd.DataFrame(spike_rows), db_path)

    pack = build_term_fact_pack(db_path, term_id="CP-2026A", reference_date="2026-06-20")
    paid_wow = next(f for f in pack.facts if f.metric_name == "Paid Search 前週比（7日対比）")
    assert paid_wow.priority == 2
    assert paid_wow.must_mention is True
    assert paid_wow.non_ad_channel is False
    assert "主指標CPA ¥1,800（前週比 +¥800／+80.0%）" in paid_wow.rendered_text

    org_wow = next(f for f in pack.facts if f.metric_name == "Organic Search 前週比（7日対比）")
    assert org_wow.non_ad_channel is True
    assert "非広告チャネルのためCPA対象外" in org_wow.rendered_text
    assert not re.search(r"CPA\s*¥", org_wow.rendered_text)

    # dashboard 遷移へ注目チャネル Paid Search が引き継がれる
    dash_transitions = [t for t in pack.allowed_transitions if t.page_key == PAGE_KEY_DASHBOARD]
    assert any("Paid Search" in t.channels for t in dash_transitions)


def test_not_started_term_and_all_excluded_overall_wow(tmp_path: Path) -> None:
    """募集前講座の遷移除外および全体前週比で比較可能0件時の保留挙動を検証する。"""
    db_path = tmp_path / "test_not_started.db"
    _seed_baseline_completed_terms(db_path)

    # 募集開始 5 日目の講座（14日未満・完全非広告）＋募集前講座（広告予算0）
    _seed_term_data(
        db_path,
        course_id="CN",
        course_name="初動講座",
        term_id="CN-2026A",
        landing_page="/lp/cn",
        rec_start="2026-06-16",
        rec_end="2026-07-15",
        data_days=5,
        target_apps=200,
        ad_budget_jpy=0,
        daily_apps=10,
        paid_sessions=0,
        include_ads=False,
    )
    upsert_course_master(
        pd.DataFrame(
            [
                {
                    "course_id": "CF",
                    "course_name": "未来講座",
                    "landing_page": "/lp/cf",
                    "term_id": "CF-2026W",
                    "term_name": "未来講座 CF-2026W",
                    "recruitment_start": "2026-08-01",
                    "recruitment_end": "2026-08-31",
                    "course_start": "2026-09-01",
                    "target_applications": 200,
                    "ad_budget_jpy": 0,
                }
            ]
        ),
        db_path,
    )

    # 募集前講座
    pack_future = build_term_fact_pack(db_path, term_id="CF-2026W", reference_date="2026-06-20")
    assert pack_future.recommended_severity == "info"
    assert pack_future.allowed_transitions == ()

    # 全体：募集中講座が広告未出稿かつ14日未満のみ → 過去終了回に広告があっても ads を stale 誤検知しない
    pack_ov = build_overall_fact_pack(db_path, reference_date="2026-06-20")
    assert "ads" not in pack_ov.stale_sources
    apps_susp = next(f for f in pack_ov.facts if f.metric_name == "全体 申込実数 前週比（保留）")
    assert apps_susp.status == FACT_STATUS_SUSPENDED
    assert "除外 1講座" in apps_susp.rendered_text


def test_insights_package_is_headless_without_streamlit() -> None:
    """src.insights のインポートが Streamlit に依存しないことを別プロセスで検証する。"""
    import subprocess
    import sys

    code = (
        "import sys; import src.insights; "
        "assert 'streamlit' not in sys.modules, 'streamlit should not be imported'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_codex_regression_partial_paid_ga4_missing_suspends_channel_and_overall(tmp_path: Path) -> None:
    """高#1: 有料チャネルのGA4行のみ欠損時、0件/-100%を誤表示せず影響チャネルと全体を保留する。"""
    db_path = tmp_path / "test_partial_ga4.db"
    _seed_baseline_completed_terms(db_path)
    _seed_term_data(
        db_path,
        course_id="PG",
        course_name="部分欠損講座",
        term_id="PG-2026A",
        landing_page="/lp/pg",
        rec_start="2026-06-01",
        rec_end="2026-06-30",
        data_days=20,
        target_apps=250,
        ad_budget_jpy=500000,
        daily_apps=12,
        paid_sessions=100,
        organic_sessions=200,
        daily_ad_cost=10000,
    )
    # 直近7日（2026-06-14〜2026-06-20）の Paid Search GA4 行だけ削除（広告費と Organic Search は残存）
    from src.db.schema import get_write_transaction

    with get_write_transaction(db_path) as conn:
        conn.execute(
            """
            DELETE FROM ga4_daily
            WHERE landing_page = '/lp/pg'
              AND channel_group = 'Paid Search'
              AND date >= '2026-06-14'
            """
        )

    pack = build_term_fact_pack(db_path, term_id="PG-2026A", reference_date="2026-06-20")
    assert any(f.metric_name == "GA4 前週比（保留）" and f.status == FACT_STATUS_SUSPENDED for f in pack.facts)
    paid_susp = [f for f in pack.facts if f.metric_name == "Paid Search 前週比（保留）"]
    assert len(paid_susp) == 1
    assert paid_susp[0].status == FACT_STATUS_SUSPENDED
    assert "-100.0%" not in paid_susp[0].rendered_text
    # Organic Search は影響を受けず通常算出
    org_ok = [f for f in pack.facts if f.metric_name == "Organic Search 前週比（7日対比）"]
    assert len(org_ok) == 1
    assert org_ok[0].status == FACT_STATUS_OK
    assert PAGE_KEY_IMPORT in {t.page_key for t in pack.allowed_transitions}


def test_codex_regression_stale_source_suspends_progress_alerts_forecast_and_funnel(tmp_path: Path) -> None:
    """高#2・中#8・中#9: ソース鮮度遅れ時に確定遅れ・緊急アラート・集客不足・空期間誘導を出さず内訳を一致させる。"""
    db_path = tmp_path / "test_stale_cascade.db"
    _seed_baseline_completed_terms(db_path)

    # 他講座（基準日 2026-06-20 まで完全取得）
    _seed_term_data(
        db_path,
        course_id="OK",
        course_name="最新講座",
        term_id="OK-2026A",
        landing_page="/lp/ok",
        rec_start="2026-06-01",
        rec_end="2026-06-30",
        data_days=20,
        target_apps=250,
        ad_budget_jpy=500000,
        daily_apps=12,
        paid_sessions=200,
        organic_sessions=300,
    )
    # 対象講座は 2026-06-05（5日分）までしか取得されていない
    _seed_term_data(
        db_path,
        course_id="ST",
        course_name="遅延更新講座",
        term_id="ST-2026A",
        landing_page="/lp/st",
        rec_start="2026-06-01",
        rec_end="2026-06-30",
        data_days=5,
        target_apps=1000,
        ad_budget_jpy=500000,
        daily_apps=5,
        paid_sessions=50,
        organic_sessions=50,
    )

    pack_term = build_term_fact_pack(db_path, term_id="ST-2026A", reference_date="2026-06-20")
    assert set(pack_term.stale_sources) == {"applications", "ga4", "ads"}
    # 確定の遅れ・日次申込ペース・確定着地見込み・確定集客不足・緊急アラートは出ない
    assert not any(f.metric_name == "目標達成率・進捗ペース" for f in pack_term.facts)
    assert not any(f.metric_name == "日次申込ペース対比" for f in pack_term.facts)
    assert not any(f.metric_name == "着地見込み【推定】" for f in pack_term.facts)
    assert not any(f.metric_name == "入口セッション充足率【推定】" for f in pack_term.facts)
    assert not any("緊急アラートを検知" in f.rendered_text for f in pack_term.facts)
    assert any(f.metric_name == "目標進捗判定（保留）" and f.status == FACT_STATUS_SUSPENDED for f in pack_term.facts)
    assert any(f.metric_name == "着地見込み【推定】（保留）" and f.status == FACT_STATUS_SUSPENDED for f in pack_term.facts)
    assert any(f.metric_name == "入口セッション充足率【推定】（保留）" and f.status == FACT_STATUS_SUSPENDED for f in pack_term.facts)

    # 中#8: 6/7〜6/20 は実績0件のため、空の直近14日間へ遷移させず全期間（6/1〜6/20）のみにする
    dash_trans = [t for t in pack_term.allowed_transitions if t.page_key == PAGE_KEY_DASHBOARD]
    assert len(dash_trans) == 1
    assert dash_trans[0].start_date == "2026-06-01"
    assert dash_trans[0].end_date == "2026-06-20"

    # 中#9: 全体ブリーフィングのステータス内訳合計が募集中件数と一致する（順調1 + 判定保留/未取得1 == 2）
    pack_ov = build_overall_fact_pack(db_path, reference_date="2026-06-20")
    m = pack_ov.metadata
    assert m["active_term_count"] == 2
    assert m["delayed_count"] == 0
    assert m["on_track_count"] == 1
    assert m["pending_count"] == 1
    assert m["delayed_count"] + m["warning_count"] + m["on_track_count"] + m["pending_count"] == m["active_term_count"]
    breakdown = next(f for f in pack_ov.facts if f.metric_name == "募集中講座ステータス内訳")
    assert "判定保留/未取得 1件" in breakdown.rendered_text


def test_codex_regression_unacknowledged_past_critical_alert_included_and_deduped(tmp_path: Path) -> None:
    """高#3: 未確認アラート件数の合算と、過去未確認緊急履歴のPriority 1反映・未来日除外を検証する。"""
    db_path = tmp_path / "test_unack.db"
    _seed_baseline_completed_terms(db_path)
    _seed_term_data(
        db_path,
        course_id="UA",
        course_name="履歴検証講座",
        term_id="UA-2026A",
        landing_page="/lp/ua",
        rec_start="2026-06-01",
        rec_end="2026-06-30",
        data_days=20,
        target_apps=250,
        ad_budget_jpy=500000,
        daily_apps=12,
        paid_sessions=200,
        organic_sessions=300,
    )
    # 過去日（6/15）の未確認緊急アラート 1 件＋未来日（6/25）の未確認緊急 1 件を履歴投入
    insert_alert_history_records(
        [
            {
                "detected_at": "2026-06-15T10:00:00+09:00",
                "reference_date": "2026-06-15",
                "fingerprint": "cvr_drop:UA-2026A:overall_completion",
                "rule_id": "cvr_drop",
                "severity": "critical",
                "term_id": "UA-2026A",
                "course_name": "履歴検証講座",
                "scope_label": "全体 ②申込完了率",
                "metric_name": "②申込完了率",
                "metric_badge": "GA4計測",
                "current_value": 0.10,
                "baseline_value": 0.40,
                "summary_text": "申込完了率が急落しました",
                "detail_json": "{}",
                "delivery_mode": "slack",
                "delivery_status": "sent",
                "delivery_error": None,
                "acknowledged": False,
            },
            {
                "detected_at": "2026-06-25T10:00:00+09:00",
                "reference_date": "2026-06-25",
                "fingerprint": "cpa_spike:UA-2026A:future_only",
                "rule_id": "cpa_spike",
                "severity": "critical",
                "term_id": "UA-2026A",
                "course_name": "履歴検証講座",
                "scope_label": "Paid Search",
                "metric_name": "主指標CPA",
                "metric_badge": "GA4計測",
                "current_value": 9999.0,
                "baseline_value": 1000.0,
                "summary_text": "未来日のテストアラート",
                "detail_json": "{}",
                "delivery_mode": "slack",
                "delivery_status": "sent",
                "delivery_error": None,
                "acknowledged": False,
            },
        ],
        db_path=db_path,
    )

    pack_term = build_term_fact_pack(db_path, term_id="UA-2026A", reference_date="2026-06-20")
    assert pack_term.recommended_severity == SEVERITY_DANGER
    assert PAGE_KEY_ALERTS in {t.page_key for t in pack_term.allowed_transitions}
    assert any("未確認の緊急アラートが残存（2026-06-15" in f.rendered_text and f.priority == 1 for f in pack_term.facts)
    assert not any("2026-06-25" in f.rendered_text for f in pack_term.facts)

    pack_ov = build_overall_fact_pack(db_path, reference_date="2026-06-20")
    assert pack_ov.metadata["unacknowledged_alert_count"] == 1
    assert pack_ov.recommended_severity == SEVERITY_DANGER
    assert PAGE_KEY_ALERTS in {t.page_key for t in pack_ov.allowed_transitions}


def test_codex_regression_overall_ads_cost_and_cpa_cohorts_separated(tmp_path: Path) -> None:
    """高#4: 全体前週比で広告費（2講座）と有料CPA（1講座）の母集団が異なる場合に別Fact・別metadataへ分離する。"""
    db_path = tmp_path / "test_ads_cpa_split.db"
    _seed_baseline_completed_terms(db_path)

    # 講座1: 申込・GA4・広告すべて最新（広告費 10,000/日、CPA=¥1,000）
    _seed_term_data(
        db_path,
        course_id="S1",
        course_name="完全講座1",
        term_id="S1-2026A",
        landing_page="/lp/s1",
        rec_start="2026-06-01",
        rec_end="2026-06-30",
        data_days=20,
        target_apps=250,
        ad_budget_jpy=500000,
        daily_apps=12,
        daily_ad_cost=10000,
    )
    # 講座2: 広告費は20日揃い（20,000/日）だが GA4 だけ 18 日（6/18）止まり → 広告費は比較可能、CPAは除外
    _seed_term_data(
        db_path,
        course_id="S2",
        course_name="GA4遅延講座2",
        term_id="S2-2026A",
        landing_page="/lp/s2",
        rec_start="2026-06-01",
        rec_end="2026-06-30",
        data_days=20,
        target_apps=250,
        ad_budget_jpy=600000,
        daily_apps=12,
        daily_ad_cost=20000,
        ga4_max_days=18,
    )

    pack = build_overall_fact_pack(db_path, reference_date="2026-06-20")
    assert set(pack.metadata["overall_wow_ads"]["included_term_ids"]) == {"S1-2026A", "S2-2026A"}
    assert pack.metadata["overall_wow_ads_cpa"]["included_term_ids"] == ["S1-2026A"]
    assert [e["term_id"] for e in pack.metadata["overall_wow_ads_cpa"]["excluded_terms"]] == ["S2-2026A"]

    cost_fact = next(f for f in pack.facts if f.metric_name == "全体 広告費 前週比（7日対比）")
    cpa_fact = next(f for f in pack.facts if f.metric_name == "全体 有料主指標CPA 前週比（7日対比）")
    assert "同一比較対象 2講座（除外 0講座）" in cost_fact.rendered_text
    assert "¥210,000" in cost_fact.rendered_text
    assert "同一比較対象 1講座・除外 1講座" in cpa_fact.rendered_text
    assert "¥1,000" in cpa_fact.rendered_text


def test_codex_regression_zero_prev_week_preserves_suspended_facts(tmp_path: Path) -> None:
    """中#5: 直前7日のセッションや広告費が0（直近7日は正）でも前週比の保留Factが消えない。"""
    db_path = tmp_path / "test_prev_zero.db"
    _seed_baseline_completed_terms(db_path)

    _seed_term_data(
        db_path,
        course_id="ZP",
        course_name="前週ゼロ講座",
        term_id="ZP-2026A",
        landing_page="/lp/zp",
        rec_start="2026-06-01",
        rec_end="2026-06-30",
        data_days=20,
        target_apps=250,
        ad_budget_jpy=500000,
        daily_apps=12,
        daily_ad_cost=10000,
    )
    # 直前7日（2026-06-07〜2026-06-13）のセッションと広告費を0へ更新（レコード自体は存在）
    from src.db.schema import get_write_transaction

    with get_write_transaction(db_path) as conn:
        conn.execute(
            """
            UPDATE ga4_daily
            SET sessions = 0, form_start = 0, application_submit = 0
            WHERE landing_page = '/lp/zp' AND date >= '2026-06-07' AND date <= '2026-06-13'
            """
        )
        conn.execute(
            """
            UPDATE ads_daily
            SET cost_jpy = 0, platform_conversions = 0
            WHERE term_id = 'ZP-2026A' AND date >= '2026-06-07' AND date <= '2026-06-13'
            """
        )

    pack_term = build_term_fact_pack(db_path, term_id="ZP-2026A", reference_date="2026-06-20")
    assert any(f.metric_name == "GA4 前週比（保留）" and f.status == FACT_STATUS_SUSPENDED for f in pack_term.facts)
    assert any(f.metric_name == "広告費・CPA 前週比（保留）" and f.status == FACT_STATUS_SUSPENDED for f in pack_term.facts)

    pack_ov = build_overall_fact_pack(db_path, reference_date="2026-06-20")
    assert any(f.metric_name == "全体 広告費 前週比（保留）" and f.status == FACT_STATUS_SUSPENDED for f in pack_ov.facts)


def test_codex_regression_forecast_border_direction_equality_and_ga4_gap_import(tmp_path: Path) -> None:
    """中#6・中#7・中#8: ボーダー時の目標差方向、同値文言・厳密予算超過、GA4中抜け時のimport遷移を検証する。"""
    db_path = tmp_path / "test_boundaries.db"
    # 完了済み2回：少し形状の異なる2回を入れてシナリオ幅（min〜max）を作る
    dates_c1 = _date_list("2026-01-01", 30)
    apps_c1 = {d: (12 if i < 20 else 6) for i, d in enumerate(dates_c1)}  # 前半寄り（Day20で240/300=80%）
    _seed_term_data(
        db_path,
        course_id="B1",
        course_name="基準講座1",
        term_id="B1-2026S",
        landing_page="/lp/b1",
        rec_start="2026-01-01",
        rec_end="2026-01-30",
        data_days=30,
        target_apps=300,
        ad_budget_jpy=300000,
        daily_apps=apps_c1,
    )
    dates_c2 = _date_list("2026-02-01", 30)
    apps_c2 = {d: (8 if i < 20 else 14) for i, d in enumerate(dates_c2)}  # 後半寄り（Day20で160/300=53.3%）
    _seed_term_data(
        db_path,
        course_id="B2",
        course_name="基準講座2",
        term_id="B2-2026S",
        landing_page="/lp/b2",
        rec_start="2026-02-01",
        rec_end="2026-03-02",
        data_days=30,
        target_apps=300,
        ad_budget_jpy=300000,
        daily_apps=apps_c2,
    )

    # 対象講座：20日経過、毎日10件（累計200件、直近7日平均 10.0件/日）、
    # 目標 300件（残10日 → 必要日次ペース 10.0件/日＝完全同値！）、
    # 広告費 10,000円 × 20日 = 200,000円（予算 200,000円＝ちょうど100.0%！）、
    # GA4 のみ途中1日（2026-06-15）中抜け欠損
    # 予測値：S(20/30)=median(0.80, 0.5333)=0.6667 → point_forecast=300, 目標310なら目標差-10でボーダー判定！
    _seed_term_data(
        db_path,
        course_id="EQ",
        course_name="境界講座",
        term_id="EQ-2026A",
        landing_page="/lp/eq",
        rec_start="2026-06-01",
        rec_end="2026-06-30",
        data_days=20,
        target_apps=300,
        ad_budget_jpy=200000,
        daily_apps=10,
        daily_ad_cost=10000,
        skip_ga4_dates={"2026-06-15"},
    )
    pack_eq = build_term_fact_pack(db_path, term_id="EQ-2026A", reference_date="2026-06-20")
    pace_fact = next(f for f in pack_eq.facts if f.metric_name == "日次申込ペース対比")
    assert pace_fact.direction == "flat"
    assert "同水準" in pace_fact.rendered_text
    assert "上回っている" not in pace_fact.rendered_text

    budget_fact = next(f for f in pack_eq.facts if f.metric_name == "広告予算消化率")
    assert "予算超過" not in budget_fact.rendered_text
    assert "100.0%" in budget_fact.rendered_text

    # 中#8: GA4 中抜け1日で import 遷移が許可される
    assert PAGE_KEY_IMPORT in {t.page_key for t in pack_eq.allowed_transitions}

    # 中#6: 目標310件・予測300件（シナリオ幅 250〜375件のボーダー・目標差 -10件）→ direction == "below_target"
    _seed_term_data(
        db_path,
        course_id="BD",
        course_name="ボーダー講座",
        term_id="BD-2026A",
        landing_page="/lp/bd",
        rec_start="2026-06-01",
        rec_end="2026-06-30",
        data_days=20,
        target_apps=310,
        ad_budget_jpy=300000,
        daily_apps=10,
    )
    pack_bd = build_term_fact_pack(db_path, term_id="BD-2026A", reference_date="2026-06-20")
    fc_fact = next(f for f in pack_bd.facts if f.category == CATEGORY_FORECAST)
    assert "ボーダー（幅次第）" in fc_fact.rendered_text
    assert fc_fact.direction == "below_target"


