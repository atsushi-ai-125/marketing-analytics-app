"""O-2 PR 2（Fact ID 検証チェッカー＆決定論テンプレート）の単体・ネガティブテスト。

仕様（private/o2_implementation_spec.md 4.1 / 7.3）の全 8 項目および
定義済みネガティブテストケースに対する 100% 検知と、決定論テンプレートの通過を検証する。
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from src.insights import (
    CLAIM_KIND_DIAGNOSIS,
    CLAIM_KIND_FACT,
    CLAIM_KIND_HYPOTHESIS,
    FactItem,
    FactPack,
    SCOPE_TERM,
    SEVERITY_DANGER,
    SEVERITY_OK,
    build_deterministic_payload,
    build_overall_fact_pack,
    build_term_fact_pack,
    generate_deterministic_insight,
    verify_insight_payload,
)
from src.insights.models import (
    AllowedTransition,
    BADGE_SHORT_ACTUAL,
    BADGE_SHORT_ESTIMATE,
    BADGE_SHORT_GA4,
    BADGE_SHORT_REFERENCE,
    CATEGORY_AD_CPA,
    CATEGORY_CHANNEL_WOW,
    CATEGORY_FORECAST,
    CATEGORY_FUNNEL,
    CATEGORY_PROGRESS,
    COMPARISON_REFERENCE_CURVE,
    COMPARISON_WOW_7D,
    KIND_DIAGNOSIS,
    KIND_FACT,
    KIND_HYPOTHESIS_HINT,
    PAGE_KEY_DASHBOARD,
    PAGE_KEY_FORECAST,
    PAGE_KEY_FUNNEL,
)
from tests.test_insights import _seed_baseline_completed_terms, _seed_term_data


def _sample_fact_pack() -> FactPack:
    """全 8 検証項目（重要度・推定ラベル・非広告・仮説・遷移・must_mention）を網羅する最小 FactPack。"""
    facts = (
        FactItem(
            fact_id="F01",
            category=CATEGORY_PROGRESS,
            kind=KIND_DIAGNOSIS,
            term_id="X-2026A",
            course_name="実践講座",
            scope_label="実践講座（X-2026A）",
            metric_name="目標達成率・進捗ペース",
            metric_badge=BADGE_SHORT_REFERENCE,
            period_start="2026-06-01",
            period_end="2026-06-20",
            baseline_start=None,
            baseline_end=None,
            comparison_mode=COMPARISON_REFERENCE_CURVE,
            days_available=20,
            numeric_value=0.484,
            unit="pct",
            direction="below_target",
            is_estimate=False,
            non_ad_channel=False,
            priority=1,
            must_mention=True,
            rendered_text="実践講座（X-2026A）は目標達成率 48.4%（参考基準 69.5%・R=0.70）で「遅れ」判定",
        ),
        FactItem(
            fact_id="F02",
            category=CATEGORY_FORECAST,
            kind=KIND_DIAGNOSIS,
            term_id="X-2026A",
            course_name="実践講座",
            scope_label="実践講座（X-2026A）",
            metric_name="着地見込み【推定】",
            metric_badge=BADGE_SHORT_ESTIMATE,
            period_start="2026-06-01",
            period_end="2026-06-30",
            baseline_start=None,
            baseline_end=None,
            comparison_mode=COMPARISON_REFERENCE_CURVE,
            days_available=20,
            numeric_value=626.0,
            unit="count",
            direction="below_target",
            is_estimate=True,
            non_ad_channel=False,
            priority=1,
            must_mention=True,
            rendered_text="実践講座（X-2026A）の着地見込み【推定】は 626件（目標差 -274件）で「目標未達見込み」",
        ),
        FactItem(
            fact_id="F03",
            category=CATEGORY_FUNNEL,
            kind=KIND_HYPOTHESIS_HINT,
            term_id="X-2026A",
            course_name="実践講座",
            scope_label="実践講座（X-2026A）",
            metric_name="申込完了率低下の確認ポイント",
            metric_badge=BADGE_SHORT_GA4,
            period_start="2026-06-10",
            period_end="2026-06-16",
            baseline_start=None,
            baseline_end=None,
            comparison_mode=COMPARISON_WOW_7D,
            days_available=7,
            numeric_value=None,
            unit=None,
            direction="down",
            is_estimate=False,
            non_ad_channel=False,
            priority=2,
            must_mention=True,
            rendered_text="フォーム要因または流入質変化を切り分ける必要あり",
        ),
        FactItem(
            fact_id="F04",
            category=CATEGORY_AD_CPA,
            kind=KIND_FACT,
            term_id="X-2026A",
            course_name="実践講座",
            scope_label="X-2026A / Paid Search",
            metric_name="Paid Search 前週比（7日対比）",
            metric_badge=BADGE_SHORT_GA4,
            period_start="2026-06-14",
            period_end="2026-06-20",
            baseline_start="2026-06-07",
            baseline_end="2026-06-13",
            comparison_mode=COMPARISON_WOW_7D,
            days_available=14,
            numeric_value=1800.0,
            unit="jpy",
            direction="up",
            is_estimate=False,
            non_ad_channel=False,
            priority=2,
            must_mention=False,
            rendered_text="実践講座の Paid Search（直近7日）は主指標CPA ¥1,800（前週比 +¥800／+80.0%）",
        ),
        FactItem(
            fact_id="F05",
            category=CATEGORY_CHANNEL_WOW,
            kind=KIND_FACT,
            term_id="X-2026A",
            course_name="実践講座",
            scope_label="X-2026A / Organic Search",
            metric_name="Organic Search 前週比（7日対比）",
            metric_badge=BADGE_SHORT_GA4,
            period_start="2026-06-14",
            period_end="2026-06-20",
            baseline_start="2026-06-07",
            baseline_end="2026-06-13",
            comparison_mode=COMPARISON_WOW_7D,
            days_available=14,
            numeric_value=1400.0,
            unit="count",
            direction="flat",
            is_estimate=False,
            non_ad_channel=True,
            priority=4,
            must_mention=False,
            rendered_text="実践講座の Organic Search（直近7日）はセッション 1,400件（非広告チャネルのためCPA対象外）",
        ),
    )
    transitions = (
        AllowedTransition("T01", PAGE_KEY_DASHBOARD, "📈 実践講座をチャネル別で確認 →", "X-2026A", "2026-06-07", "2026-06-20", ("Paid Search",), "Paid Search CPA確認"),
        AllowedTransition("T02", PAGE_KEY_FUNNEL, "🔍 実践講座のファネル分析を確認 →", "X-2026A", "2026-06-01", "2026-06-20", (), "ファネル確認"),
        AllowedTransition("T03", PAGE_KEY_FORECAST, "🔮 実践講座の着地予測を確認 →", "X-2026A", None, None, (), "着地予測確認"),
    )
    return FactPack(
        scope_type=SCOPE_TERM,
        scope_key="X-2026A",
        scope_title="実践講座（X-2026A）",
        reference_date="2026-06-20",
        source_max_dates={"applications": "2026-06-20", "ga4": "2026-06-20", "ads": "2026-06-20"},
        stale_sources=(),
        recommended_severity=SEVERITY_DANGER,
        facts=facts,
        allowed_transitions=transitions,
        metadata={"term_id": "X-2026A"},
        fact_pack_hash="0123456789abcdef",
    )


def _valid_payload() -> dict[str, Any]:
    return {
        "severity": SEVERITY_DANGER,
        "headline": {"text": "{{F01}}となっており、{{F02}}です。", "fact_ids": ["F01", "F02"]},
        "factor_candidates": [
            {"claim_id": "fc_1", "kind": CLAIM_KIND_DIAGNOSIS, "text": "{{F01}}と診断されています。", "fact_ids": ["F01"]},
            {"claim_id": "fc_2", "kind": CLAIM_KIND_HYPOTHESIS, "text": "{{F03}}の可能性があるため確認してください。", "fact_ids": ["F03"]},
        ],
        "channel_highlights": [
            {"claim_id": "ch_1", "text": "{{F04}}となっています。", "fact_ids": ["F04"]},
            {"claim_id": "ch_2", "text": "一方、{{F05}}であり、CPA対象外として流入推移を確認します。", "fact_ids": ["F05"]},
        ],
        "recommended_actions": [
            {"transition_id": "T01", "reason_text": "{{F04}}を踏まえ、対象画面で詳細を確認してください。", "fact_ids": ["F04"]},
        ],
    }


def test_verifier_passes_valid_payload_and_expands_placeholders() -> None:
    """正常な Tool Use 出力が全 8 項目を通過し、プレースホルダーが正しく展開される。"""
    pack = _sample_fact_pack()
    res = verify_insight_payload(pack, _valid_payload())

    assert res.passed is True
    assert res.errors == ()
    assert res.checked_fact_count == 5
    assert res.must_mention_coverage == pytest.approx(1.0)
    assert res.rendered is not None
    assert "48.4%" in res.rendered.headline.rendered_text
    assert "着地見込み【推定】は 626件" in res.rendered.headline.rendered_text
    assert res.rendered.recommended_actions[0].channels == ("Paid Search",)
    assert res.to_retry_feedback() == ""


@pytest.mark.parametrize(
    "bad_text",
    [
        "{{F01}}で3000円の悪化です。",
        "{{F01}}で３０００円の悪化です。",
        "{{F01}}で1.2万円の増加です。",
        "{{F01}}で約千件の不足です。",
        "{{F01}}で+3%の変化です。",
        "{{F01}}で1.5倍になっています。",
        "{{F01}}で第1位の優先度です。",
        "{{F01}}は10/31時点の状況です。",
        "{{F01}}で三割の低下です。",
        "{{F01}}はポイント差が開いています。",
        "{{F01}}。申込はゼロ件です。",
        "{{F01}}。申込は零件です。",
    ],
)
def test_verifier_negative_blocks_free_text_numeric_injection(bad_text: str) -> None:
    """ネガティブテスト: 自由記述へのあらゆる数値・単位・漢数字数量混入を 100% 検知する。"""
    pack = _sample_fact_pack()
    payload = _valid_payload()
    payload["headline"] = {"text": bad_text, "fact_ids": ["F01"]}

    res = verify_insight_payload(pack, payload)
    assert res.passed is False
    assert any(e.code == "FREE_TEXT_NUMERIC" for e in res.errors)
    assert res.rendered is None


def test_verifier_negative_fact_id_mismatch_unknown_and_malformed() -> None:
    """ネガティブテスト: fact_ids と本文プレースホルダーの不一致・未知ID・不正構文を検知する。"""
    pack = _sample_fact_pack()

    # 1) 本文と fact_ids の不一致
    p1 = _valid_payload()
    p1["headline"] = {"text": "{{F01}}です。", "fact_ids": ["F01", "F02"]}
    r1 = verify_insight_payload(pack, p1)
    assert r1.passed is False
    assert any(e.code == "FACT_ID_MISMATCH" for e in r1.errors)

    # 2) 未知 ID {{F99}}
    p2 = _valid_payload()
    p2["channel_highlights"][0] = {"claim_id": "ch_1", "text": "{{F99}}です。", "fact_ids": ["F99"]}
    r2 = verify_insight_payload(pack, p2)
    assert r2.passed is False
    assert any(e.code == "UNKNOWN_FACT_ID" for e in r2.errors)

    # 3) 不正プレースホルダー構文 {{F1}}
    p3 = _valid_payload()
    p3["headline"] = {"text": "{{F01}}と{{F1}}です。", "fact_ids": ["F01"]}
    r3 = verify_insight_payload(pack, p3)
    assert r3.passed is False
    assert any(e.code == "MALFORMED_PLACEHOLDER" for e in r3.errors)


def test_verifier_negative_missing_estimate_label_after_expansion() -> None:
    """ネガティブテスト: 推定値 Fact の展開後テキストから【推定】ラベルが欠落した破損を検知する。"""
    pack = _sample_fact_pack()
    broken_facts = list(pack.facts)
    f02 = broken_facts[1]
    broken_facts[1] = FactItem(**{**f02.__dict__, "rendered_text": "着地見込みは 626件で目標未達見込み"})
    broken_pack = FactPack(**{**pack.__dict__, "facts": tuple(broken_facts)})

    res = verify_insight_payload(broken_pack, _valid_payload())
    assert res.passed is False
    assert any(e.code == "MISSING_ESTIMATE_LABEL" for e in res.errors)


def test_verifier_negative_causal_assertion_and_kind_mismatch() -> None:
    """ネガティブテスト: 因果断定・仮説ヘッジ欠如・観測事実のみでの diagnosis 偽装を検知する。"""
    pack = _sample_fact_pack()

    # 1) 強い因果断定
    p1 = _valid_payload()
    p1["factor_candidates"][1]["text"] = "{{F03}}はフォーム障害が原因で確定です。"
    r1 = verify_insight_payload(pack, p1)
    assert r1.passed is False
    assert any(e.code == "CAUSAL_ASSERTION" for e in r1.errors)

    # 2) hypothesis なのに控えめ表現なし
    p2 = _valid_payload()
    p2["factor_candidates"][1]["text"] = "{{F03}}であり対応が必要です。"
    r2 = verify_insight_payload(pack, p2)
    assert r2.passed is False
    assert any(e.code == "HYPOTHESIS_MISSING_HEDGE" for e in r2.errors)

    # 3) fact 種別のみ（F04）を参照して kind='diagnosis' を指定
    p3 = _valid_payload()
    p3["factor_candidates"][0] = {
        "claim_id": "fc_1",
        "kind": CLAIM_KIND_DIAGNOSIS,
        "text": "{{F04}}と診断されています。",
        "fact_ids": ["F04"],
    }
    r3 = verify_insight_payload(pack, p3)
    assert r3.passed is False
    assert any(e.code == "DIAGNOSIS_KIND_MISMATCH" for e in r3.errors)


def test_verifier_negative_non_ad_cpa_severity_downgrade_transition_and_p1_omission() -> None:
    """ネガティブテスト: 非広告CPA評価・重要度引き下げ・許可外遷移ID・Priority 1全省略を検知する。"""
    pack = _sample_fact_pack()

    # 1) 非広告チャネルへの CPA 評価言及（許可される「CPA対象外」は正常テストで通過確認済み）
    p1 = _valid_payload()
    p1["channel_highlights"][1]["text"] = "{{F05}}のCPAが悪化しています。"
    r1 = verify_insight_payload(pack, p1)
    assert r1.passed is False
    assert any(e.code == "NON_AD_CHANNEL_CPA" for e in r1.errors)

    # 2) 重要度引き下げ（danger -> ok）
    p2 = _valid_payload()
    p2["severity"] = SEVERITY_OK
    r2 = verify_insight_payload(pack, p2)
    assert r2.passed is False
    assert any(e.code == "SEVERITY_DOWNGRADE" for e in r2.errors)

    # 3) 許可リスト外の transition_id
    p3 = _valid_payload()
    p3["recommended_actions"][0]["transition_id"] = "T99"
    r3 = verify_insight_payload(pack, p3)
    assert r3.passed is False
    assert any(e.code == "INVALID_TRANSITION_ID" for e in r3.errors)

    # 4) Priority 1 重要事象（F01, F02）の全省略
    p4 = copy.deepcopy(_valid_payload())
    p4["headline"] = {"text": "{{F04}}となっています。", "fact_ids": ["F04"]}
    p4["factor_candidates"] = [
        {"claim_id": "fc_1", "kind": CLAIM_KIND_FACT, "text": "{{F04}}という状況です。", "fact_ids": ["F04"]},
    ]
    r4 = verify_insight_payload(pack, p4)
    assert r4.passed is False
    assert any(e.code == "MISSING_PRIORITY1_MUST_MENTION" for e in r4.errors)
    assert "MISSING_PRIORITY1_MUST_MENTION" in r4.to_retry_feedback()

    # 5) チャネル入れ替え（Paid Search の F04 を参照しながら自由記述に Paid Social を書く）
    p5 = _valid_payload()
    p5["channel_highlights"][0]["text"] = "Paid Social では{{F04}}となっています。"
    r5 = verify_insight_payload(pack, p5)
    assert r5.passed is False
    assert any(e.code == "CHANNEL_SWAP" for e in r5.errors)

    # 6) hypothesis_hint のみ（F03）を参照して kind='fact' と断定
    p6 = _valid_payload()
    p6["factor_candidates"][1] = {
        "claim_id": "fc_2",
        "kind": CLAIM_KIND_FACT,
        "text": "{{F03}}という事実です。",
        "fact_ids": ["F03"],
    }
    r6 = verify_insight_payload(pack, p6)
    assert r6.passed is False
    assert any(e.code == "FACT_KIND_MISMATCH" for e in r6.errors)


def test_deterministic_fallback_passes_verifier_across_all_pack_scenarios(tmp_path: Path) -> None:
    """決定論テンプレートが全体・遅れ・終了回・募集前（遷移0件）の全 FactPack で Verifier を通過する。"""
    # 1) サンプル FactPack
    pack = _sample_fact_pack()
    payload, res = generate_deterministic_insight(pack)
    assert res.passed is True
    assert payload["severity"] == SEVERITY_DANGER
    assert res.must_mention_hit >= 2
    assert res.rendered is not None
    assert len(res.rendered.recommended_actions) == 2

    # 2) 合成 DB 由来の実 FactPack 各種（全体・遅れ募集中・終了回・募集前）
    db_path = tmp_path / "test_fallback.db"
    _seed_baseline_completed_terms(db_path)
    _seed_term_data(
        db_path,
        course_id="D1",
        course_name="実践講座",
        term_id="D1-2026A",
        landing_page="/lp/d1",
        rec_start="2026-06-01",
        rec_end="2026-06-30",
        data_days=20,
        target_apps=1000,
        ad_budget_jpy=400000,
        daily_apps=8,
        paid_sessions=60,
        organic_sessions=90,
        daily_ad_cost=8000,
    )
    from src.db.repository import upsert_course_master
    import pandas as pd

    upsert_course_master(
        pd.DataFrame(
            [
                {
                    "course_id": "F1",
                    "course_name": "未来講座",
                    "landing_page": "/lp/f1",
                    "term_id": "F1-2026W",
                    "term_name": "未来講座 F1-2026W",
                    "recruitment_start": "2026-09-01",
                    "recruitment_end": "2026-09-30",
                    "course_start": "2026-10-01",
                    "target_applications": 200,
                    "ad_budget_jpy": 0,
                }
            ]
        ),
        db_path,
    )

    packs = [
        build_overall_fact_pack(db_path, reference_date="2026-06-20"),
        build_term_fact_pack(db_path, term_id="D1-2026A", reference_date="2026-06-20"),
        build_term_fact_pack(db_path, term_id="C1-2026S", reference_date="2026-06-20"),
        build_term_fact_pack(db_path, term_id="F1-2026W", reference_date="2026-06-20"),
    ]
    for p in packs:
        fb_payload = build_deterministic_payload(p)
        fb_payload2, fb_res = generate_deterministic_insight(p)
        assert fb_payload == fb_payload2  # 完全決定論
        assert fb_res.passed is True
        assert fb_res.errors == ()
        assert fb_res.rendered is not None
        if not p.allowed_transitions:
            assert fb_res.rendered.recommended_actions == ()
        else:
            assert 1 <= len(fb_res.rendered.recommended_actions) <= 2


def test_codex_pr2_regression_fallback_ok_with_cpa_must_mention_does_not_deny_deterioration(
    tmp_path: Path,
) -> None:
    """高#1: 進捗順調（severity=ok）でも CPA 急騰（must_mention=True）時に悪化否定の見出しを出さない。"""
    from src.db.repository import upsert_ads_daily
    from tests.test_insights import _date_list
    import pandas as pd

    db_path = tmp_path / "test_ok_cpa_spike.db"
    _seed_baseline_completed_terms(db_path)
    _seed_term_data(
        db_path,
        course_id="OKC",
        course_name="順調CPA悪化講座",
        term_id="OKC-2026A",
        landing_page="/lp/okc",
        rec_start="2026-06-01",
        rec_end="2026-06-30",
        data_days=20,
        target_apps=250,
        ad_budget_jpy=600000,
        daily_apps=12,
        paid_sessions=200,
        organic_sessions=300,
        daily_ad_cost=10000,
    )
    # 直近7日のみ広告費 10,000 → 14,000（CPA +40%・must_mention=True、ただし O-1 アラート未満・進捗順調）
    dates_20 = _date_list("2026-06-01", 20)
    upsert_ads_daily(
        pd.DataFrame(
            [
                {
                    "date": d,
                    "platform": "Google広告",
                    "campaign_name": "OKC-2026A_search",
                    "course_id": "OKC",
                    "term_id": "OKC-2026A",
                    "impressions": 2000,
                    "clicks": 120,
                    "cost_jpy": 14000,
                    "platform_conversions": 10.0,
                }
                for d in dates_20[13:]
            ]
        ),
        db_path,
    )

    pack = build_term_fact_pack(db_path, term_id="OKC-2026A", reference_date="2026-06-20")
    _, res = generate_deterministic_insight(pack)
    assert res.passed is True
    assert res.rendered is not None
    assert "大きな悪化は確認されていません" not in res.rendered.headline.rendered_text


def test_codex_pr2_regression_non_ad_cpa_nfkc_casefold_estimate_cause_coverage_and_braces() -> None:
    """高#2・中#3〜#7・低#8 の全境界ケースを Verifier が確実に検知することを検証する。"""
    pack = _sample_fact_pack()

    # 高#2: 「CPA対象外ですがCPAが悪化」および全角「ＣＰＡが高い」
    for bad_cpa_text in (
        "{{F05}}はCPA対象外ですがCPAが悪化しています。",
        "{{F05}}のＣＰＡが高いです。",
    ):
        p = _valid_payload()
        p["channel_highlights"][1]["text"] = bad_cpa_text
        r = verify_insight_payload(pack, p)
        assert r.passed is False
        assert any(e.code == "NON_AD_CHANNEL_CPA" for e in r.errors)

    # 中#3: 小文字チャネル名入れ替え（paid social）
    p3 = _valid_payload()
    p3["channel_highlights"][0]["text"] = "paid social では{{F04}}です。"
    r3 = verify_insight_payload(pack, p3)
    assert r3.passed is False
    assert any(e.code == "CHANNEL_SWAP" for e in r3.errors)

    # 中#4: 破損した推定Factと自由文「【推定ではない】」の組み合わせ、および別推定Fact同居
    broken_facts = list(pack.facts)
    broken_facts[1] = FactItem(**{**broken_facts[1].__dict__, "rendered_text": "着地見込みは 626件で目標未達見込み"})
    broken_pack = FactPack(**{**pack.__dict__, "facts": tuple(broken_facts)})
    p4 = _valid_payload()
    p4["headline"] = {"text": "{{F01}}で、{{F02}}（【推定ではない】）。", "fact_ids": ["F01", "F02"]}
    r4 = verify_insight_payload(broken_pack, p4)
    assert r4.passed is False
    assert any(e.code == "MISSING_ESTIMATE_LABEL" for e in r4.errors)

    # 中#5: 仮説欄での明示的原因断定文＋後続「確認してください」
    p5 = _valid_payload()
    p5["factor_candidates"][1]["text"] = "{{F03}}。原因はフォームの不具合です。詳細を確認してください。"
    r5 = verify_insight_payload(pack, p5)
    assert r5.passed is False
    assert any(e.code == "CAUSAL_ASSERTION" for e in r5.errors)

    # 中#7: 本文に F04 のみ書き fact_ids に未引用の F01/F02 を水増し宣言しても再現率 0・Priority 1 全省略を検知
    p7 = copy.deepcopy(_valid_payload())
    p7["headline"] = {"text": "{{F04}}です。", "fact_ids": ["F01", "F02", "F04"]}
    p7["factor_candidates"] = [
        {"claim_id": "fc_1", "kind": CLAIM_KIND_FACT, "text": "{{F04}}という状況です。", "fact_ids": ["F04"]},
    ]
    r7 = verify_insight_payload(pack, p7)
    assert r7.passed is False
    assert r7.must_mention_coverage == pytest.approx(0.0)
    codes7 = {e.code for e in r7.errors}
    assert "FACT_ID_MISMATCH" in codes7
    assert "MISSING_PRIORITY1_MUST_MENTION" in codes7

    # 低#8: 三重括弧 {{{F04}}} の検知
    p8 = _valid_payload()
    p8["channel_highlights"][0]["text"] = "{{{F04}}}となっています。"
    r8 = verify_insight_payload(pack, p8)
    assert r8.passed is False
    assert any(e.code == "MALFORMED_PLACEHOLDER" for e in r8.errors)

