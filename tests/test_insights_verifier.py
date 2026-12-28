"""O-2（Fact ID 検証チェッカー＆決定論テンプレート）の単体・ネガティブテスト（構造分離方式 v2）。

全 8 項目（数値混入禁止・波括弧混入禁止・因果断定禁止・非広告CPA保護・推定ラベル保持・
遷移先整合・Priority 1 100%網羅）の検知と、改善後決定論テンプレートの通過を検証する。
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
    BADGE_SHORT_ESTIMATE,
    BADGE_SHORT_GA4,
    BADGE_SHORT_REFERENCE,
    CATEGORY_AD_CPA,
    CATEGORY_CHANNEL_WOW,
    CATEGORY_DATA_QUALITY,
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
    PAGE_KEY_IMPORT,
)
from tests.test_insights import _seed_baseline_completed_terms, _seed_term_data


def _sample_fact_pack() -> FactPack:
    """全 8 検証項目（重要度・推定ラベル・非広告・仮説・遷移・Priority 1 must_mention）を網羅する最小 FactPack。"""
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
    """構造分離スキーマ（severity・claim_id・{{Fxx}} なし）の正常ペイロード。"""
    return {
        "headline": {
            "text": "実践講座は進捗の遅れと着地未達見込みが重なっており、優先的な確認が必要です。",
            "fact_ids": ["F01", "F02"],
        },
        "factor_candidates": [
            {
                "kind": CLAIM_KIND_DIAGNOSIS,
                "text": "参考基準に対する進捗の遅れが主要課題として診断されています。",
                "fact_ids": ["F01"],
            },
            {
                "kind": CLAIM_KIND_HYPOTHESIS,
                "text": "フォーム要因や流入質の変化が影響している可能性があるため、切り分け確認を推奨します。",
                "fact_ids": ["F03"],
            },
        ],
        "channel_highlights": [
            {
                "text": "有料検索チャネルでは獲得単価の上昇が目立っています。",
                "fact_ids": ["F04"],
            },
            {
                "text": "自然検索チャネルは非広告のためCPA対象外として、流入推移を継続確認します。",
                "fact_ids": ["F05"],
            },
        ],
        "recommended_actions": [
            {
                "transition_id": "T01",
                "reason_text": "獲得単価の上昇要因を把握するため、対象チャネルの推移を確認してください。",
                "fact_ids": ["F04"],
            },
        ],
    }


def test_verifier_passes_valid_payload_and_composes_evidence() -> None:
    """正常な構造分離出力が全 8 項目を通過し、Python 側で severity / claim_id / 根拠行が組み立てられる。"""
    pack = _sample_fact_pack()
    res = verify_insight_payload(pack, _valid_payload())

    assert res.passed is True
    assert res.errors == ()
    assert res.checked_fact_count == 5
    assert res.must_mention_coverage == pytest.approx(1.0)
    assert res.priority1_must_total == 2
    assert res.priority1_must_hit == 2
    assert res.rendered is not None
    assert res.rendered.severity == SEVERITY_DANGER
    assert res.rendered.factor_candidates[0].claim_id == "fc_1"
    assert res.rendered.channel_highlights[0].claim_id == "ch_1"
    assert len(res.rendered.headline.evidence_texts) == 2
    assert "48.4%" in res.rendered.headline.rendered_text
    assert "着地見込み【推定】は 626件" in res.rendered.headline.rendered_text
    assert res.rendered.recommended_actions[0].channels == ("Paid Search",)
    assert res.to_retry_feedback() == ""


@pytest.mark.parametrize(
    "bad_text",
    [
        "獲得単価が3000円悪化しています。",
        "獲得単価が３０００円悪化しています。",
        "広告費が1.2万円増加しています。",
        "申込が約千件不足しています。",
        "達成率が+3%変化しています。",
        "前週比で1.5倍になっています。",
        "第1位の優先度です。",
        "10/31時点の状況です。",
        "三割の低下です。",
        "ポイント差が開いています。",
        "申込はゼロ件です。",
        "申込は零件です。",
        "直近7日で変化があります。",
        "②申込完了率を確認してください。",
        "講座X-2026Aの進捗を確認してください。",
    ],
)
def test_verifier_negative_blocks_free_text_numeric_injection(bad_text: str) -> None:
    """ネガティブテスト: 本文へのあらゆる数値・期間・丸数字・講座ID・単位・漢数字数量混入を 100% 検知する。"""
    pack = _sample_fact_pack()
    payload = _valid_payload()
    payload["headline"] = {"text": bad_text, "fact_ids": ["F01", "F02"]}

    res = verify_insight_payload(pack, payload)
    assert res.passed is False
    assert any(e.code == "FREE_TEXT_NUMERIC" for e in res.errors)
    assert res.rendered is None


def test_verifier_negative_blocks_braces_unknown_ids_and_too_many_fact_ids() -> None:
    """ネガティブテスト: 本文の波括弧/プレースホルダー混入・未知ID・4件以上指定を検知する。"""
    pack = _sample_fact_pack()

    # 1) 本文への {{F01}} 混入
    p1 = _valid_payload()
    p1["headline"] = {"text": "{{F01}}の確認が必要です。", "fact_ids": ["F01", "F02"]}
    r1 = verify_insight_payload(pack, p1)
    assert r1.passed is False
    assert any(e.code == "MALFORMED_PLACEHOLDER" for e in r1.errors)

    # 2) 未知 ID F99
    p2 = _valid_payload()
    p2["channel_highlights"][0] = {"text": "チャネル状況を確認します。", "fact_ids": ["F99"]}
    r2 = verify_insight_payload(pack, p2)
    assert r2.passed is False
    assert any(e.code == "UNKNOWN_FACT_ID" for e in r2.errors)

    # 3) 1 項目に 4 件以上の fact_ids
    p3 = _valid_payload()
    p3["headline"] = {"text": "全体の状況を確認します。", "fact_ids": ["F01", "F02", "F03", "F04"]}
    r3 = verify_insight_payload(pack, p3)
    assert r3.passed is False
    assert any(e.code == "TOO_MANY_FACT_IDS" for e in r3.errors)


def test_verifier_negative_missing_estimate_label() -> None:
    """ネガティブテスト: 推定値 Fact の根拠テキストから【推定】ラベルが欠落した破損を検知する。"""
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
    p1["factor_candidates"][1]["text"] = "フォーム障害が原因で確定です。"
    r1 = verify_insight_payload(pack, p1)
    assert r1.passed is False
    assert any(e.code == "CAUSAL_ASSERTION" for e in r1.errors)

    # 2) 文単位の原因断定＋後続「確認してください」
    p1b = _valid_payload()
    p1b["factor_candidates"][1]["text"] = "原因はフォームの不具合です。詳細を確認してください。"
    r1b = verify_insight_payload(pack, p1b)
    assert r1b.passed is False
    assert any(e.code == "CAUSAL_ASSERTION" for e in r1b.errors)

    # 3) hypothesis なのに控えめ表現なし
    p2 = _valid_payload()
    p2["factor_candidates"][1]["text"] = "フォーム要因への対応が急務です。"
    r2 = verify_insight_payload(pack, p2)
    assert r2.passed is False
    assert any(e.code == "HYPOTHESIS_MISSING_HEDGE" for e in r2.errors)

    # 4) fact 種別のみ（F04）を参照して kind='diagnosis' を指定
    p3 = _valid_payload()
    p3["factor_candidates"][0] = {
        "kind": CLAIM_KIND_DIAGNOSIS,
        "text": "広告効率が悪化と診断されています。",
        "fact_ids": ["F04"],
    }
    r3 = verify_insight_payload(pack, p3)
    assert r3.passed is False
    assert any(e.code == "DIAGNOSIS_KIND_MISMATCH" for e in r3.errors)

    # 5) hypothesis_hint のみ（F03）を参照して kind='fact' と断定
    p4 = _valid_payload()
    p4["factor_candidates"][1] = {
        "kind": CLAIM_KIND_FACT,
        "text": "フォーム要因が事実として確認されています。",
        "fact_ids": ["F03"],
    }
    r4 = verify_insight_payload(pack, p4)
    assert r4.passed is False
    assert any(e.code == "FACT_KIND_MISMATCH" for e in r4.errors)


def test_verifier_negative_non_ad_cpa_severity_transition_alignment_and_p1_partial_omission() -> None:
    """ネガティブテスト: 非広告CPA・重要度引き下げ・遷移先不整合・Priority 1 の1件漏れ・チャネル入替を検知する。"""
    pack = _sample_fact_pack()

    # 1) 非広告チャネルへの CPA 評価言及（全角含む）
    for bad_cpa in ("CPA対象外ですがCPAが悪化しています。", "ＣＰＡが高い状況です。"):
        p1 = _valid_payload()
        p1["channel_highlights"][1]["text"] = bad_cpa
        r1 = verify_insight_payload(pack, p1)
        assert r1.passed is False
        assert any(e.code == "NON_AD_CHANNEL_CPA" for e in r1.errors)

    # 2) 明示指定された重要度の引き下げ（danger -> ok）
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

    # 4) 遷移先の用途（forecast）に不適合なカテゴリ（F04: ad_cpa のみ）を紐づけ
    p3b = _valid_payload()
    p3b["recommended_actions"][0] = {
        "transition_id": "T03",
        "reason_text": "着地予測画面で詳細を確認してください。",
        "fact_ids": ["F04"],
    }
    r3b = verify_insight_payload(pack, p3b)
    assert r3b.passed is False
    assert any(e.code == "TRANSITION_CATEGORY_MISMATCH" for e in r3b.errors)

    # 5) 遷移先の講座（X-2026A）と別講座 Fact の不整合
    other_term_fact = FactItem(**{**pack.facts[3].__dict__, "fact_id": "F06", "term_id": "Y-2026B"})
    pack_multi = FactPack(**{**pack.__dict__, "facts": pack.facts + (other_term_fact,)})
    p3c = _valid_payload()
    p3c["recommended_actions"][0]["fact_ids"] = ["F06"]
    r3c = verify_insight_payload(pack_multi, p3c)
    assert r3c.passed is False
    assert any(e.code == "TRANSITION_TERM_MISMATCH" for e in r3c.errors)

    # 6) Priority 1 重要事象（F01, F02）のうち F02 が 1 件でも欠落したらエラー（100%網羅要求）
    p4 = copy.deepcopy(_valid_payload())
    p4["headline"] = {"text": "進捗の遅れを確認してください。", "fact_ids": ["F01"]}
    r4 = verify_insight_payload(pack, p4)
    assert r4.passed is False
    assert r4.priority1_must_total == 2
    assert r4.priority1_must_hit == 1
    assert any(e.code == "MISSING_PRIORITY1_MUST_MENTION" for e in r4.errors)
    assert "F02" in r4.to_retry_feedback()

    # 7) チャネル入れ替え（Paid Search の F04 を参照しながら本文に paid social を書く）
    p5 = _valid_payload()
    p5["channel_highlights"][0]["text"] = "paid social では獲得単価が悪化しています。"
    r5 = verify_insight_payload(pack, p5)
    assert r5.passed is False
    assert any(e.code == "CHANNEL_SWAP" for e in r5.errors)


def test_deterministic_fallback_achieves_full_must_mention_and_distinct_actions(tmp_path: Path) -> None:
    """改善後決定論テンプレートが全 must_mention を網羅し、遷移理由・根拠の重複を避け全シナリオで通過する。"""
    # 1) サンプル FactPack（must_mention 3件すべて網羅＋異なる遷移2件・異なる根拠）
    pack = _sample_fact_pack()
    payload, res = generate_deterministic_insight(pack)
    assert res.passed is True
    assert res.must_mention_coverage == pytest.approx(1.0)
    assert res.priority1_must_hit == res.priority1_must_total
    assert res.rendered is not None
    assert len(res.rendered.recommended_actions) == 2
    assert res.rendered.recommended_actions[0].fact_ids != res.rendered.recommended_actions[1].fact_ids
    assert res.rendered.recommended_actions[0].reason_template != res.rendered.recommended_actions[1].reason_template

    # 2) 完了回で軽微なデータ品質メモ（priority=2, must_mention=False）より最終実績（progress, priority=3）を結論優先
    closed_facts = (
        FactItem(
            fact_id="F01",
            category=CATEGORY_DATA_QUALITY,
            kind=KIND_FACT,
            term_id="Z-2026S",
            course_name="終了講座",
            scope_label="終了講座（Z-2026S）",
            metric_name="広告欠損",
            metric_badge=BADGE_SHORT_GA4,
            period_start=None,
            period_end=None,
            baseline_start=None,
            baseline_end=None,
            comparison_mode=COMPARISON_REFERENCE_CURVE,
            days_available=None,
            numeric_value=1.0,
            unit="days",
            direction=None,
            is_estimate=False,
            non_ad_channel=False,
            priority=2,
            must_mention=False,
            rendered_text="広告データ欠損日が 1日あります",
        ),
        FactItem(
            fact_id="F02",
            category=CATEGORY_PROGRESS,
            kind=KIND_FACT,
            term_id="Z-2026S",
            course_name="終了講座",
            scope_label="終了講座（Z-2026S）",
            metric_name="最終実績",
            metric_badge=BADGE_SHORT_REFERENCE,
            period_start=None,
            period_end=None,
            baseline_start=None,
            baseline_end=None,
            comparison_mode=COMPARISON_REFERENCE_CURVE,
            days_available=None,
            numeric_value=1.05,
            unit="pct",
            direction="above_target",
            is_estimate=False,
            non_ad_channel=False,
            priority=3,
            must_mention=False,
            rendered_text="終了講座（Z-2026S）（募集終了）の最終実績は 105.0%で「終了（達成）」",
        ),
    )
    closed_pack = FactPack(
        scope_type=SCOPE_TERM,
        scope_key="Z-2026S",
        scope_title="終了講座（Z-2026S）",
        reference_date="2026-06-20",
        source_max_dates={"applications": "2026-06-20"},
        stale_sources=(),
        recommended_severity=SEVERITY_OK,
        facts=closed_facts,
        allowed_transitions=(
            AllowedTransition("T01", PAGE_KEY_IMPORT, "📥 データ管理を確認 →", None, None, None, (), "欠損確認"),
        ),
        fact_pack_hash="closed1234567890",
    )
    closed_payload, closed_res = generate_deterministic_insight(closed_pack)
    assert closed_res.passed is True
    assert closed_payload["headline"]["fact_ids"] == ["F02"]
    assert closed_payload["recommended_actions"][0]["fact_ids"] == ["F01"]

    # 3) 合成 DB 由来の実 FactPack 各種（全体・遅れ募集中・終了回・募集前）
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
        assert fb_payload == fb_payload2
        assert fb_res.passed is True
        assert fb_res.errors == ()
        assert fb_res.rendered is not None
        assert fb_res.priority1_must_hit == fb_res.priority1_must_total
        if not p.allowed_transitions:
            assert fb_res.rendered.recommended_actions == ()
        else:
            assert 1 <= len(fb_res.rendered.recommended_actions) <= 2


def test_codex_pr2_regression_fallback_ok_with_cpa_must_mention_does_not_deny_deterioration(
    tmp_path: Path,
) -> None:
    """進捗順調（severity=ok）でも CPA 急騰（must_mention=True）時に悪化否定の見出しを出さない。"""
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
    assert "安定して推移" not in res.rendered.headline.rendered_text


def test_codex_pr35_regression_fallback_no_false_diagnosis_and_many_priority1() -> None:
    """高#1・高#2: 順調/算出不可で誤診しないこと、および 18件/25件の大量 Priority 1 でも停止しないこと。"""
    from src.insights.models import FACT_STATUS_SUSPENDED

    # 高#1-a: 順調な講座（目標達成見込み・充足率100%）で「ギャップ」「課題」を誤診しない
    ok_facts = (
        FactItem(
            fact_id="F01",
            category=CATEGORY_PROGRESS,
            kind=KIND_DIAGNOSIS,
            term_id="OK-2026A",
            course_name="順調講座",
            scope_label="順調講座（OK-2026A）",
            metric_name="進捗",
            metric_badge=BADGE_SHORT_REFERENCE,
            period_start="2026-06-01",
            period_end="2026-06-20",
            baseline_start=None,
            baseline_end=None,
            comparison_mode=COMPARISON_REFERENCE_CURVE,
            days_available=20,
            numeric_value=0.70,
            unit="pct",
            direction="above_target",
            is_estimate=False,
            non_ad_channel=False,
            priority=3,
            must_mention=False,
            rendered_text="順調講座は順調ペース",
        ),
        FactItem(
            fact_id="F02",
            category=CATEGORY_FORECAST,
            kind=KIND_DIAGNOSIS,
            term_id="OK-2026A",
            course_name="順調講座",
            scope_label="順調講座（OK-2026A）",
            metric_name="着地見込み【推定】",
            metric_badge=BADGE_SHORT_ESTIMATE,
            period_start="2026-06-01",
            period_end="2026-06-30",
            baseline_start=None,
            baseline_end=None,
            comparison_mode=COMPARISON_REFERENCE_CURVE,
            days_available=20,
            numeric_value=300.0,
            unit="count",
            direction="above_target",
            is_estimate=True,
            non_ad_channel=False,
            priority=3,
            must_mention=False,
            rendered_text="順調講座の着地見込み【推定】は 300件で「目標達成見込み」",
        ),
        FactItem(
            fact_id="F03",
            category=CATEGORY_FUNNEL,
            kind=KIND_DIAGNOSIS,
            term_id="OK-2026A",
            course_name="順調講座",
            scope_label="順調講座（OK-2026A）",
            metric_name="必要日次セッション",
            metric_badge=BADGE_SHORT_ESTIMATE,
            period_start="2026-06-14",
            period_end="2026-06-20",
            baseline_start=None,
            baseline_end=None,
            comparison_mode=COMPARISON_WOW_7D,
            days_available=7,
            numeric_value=1.0,
            unit="pct",
            direction="above_target",
            is_estimate=True,
            non_ad_channel=False,
            priority=3,
            must_mention=False,
            rendered_text="必要日次セッション目安【推定値】に対し充足率 100.0%（十分）",
        ),
    )
    ok_pack = FactPack(
        scope_type=SCOPE_TERM,
        scope_key="OK-2026A",
        scope_title="順調講座（OK-2026A）",
        reference_date="2026-06-20",
        source_max_dates={"applications": "2026-06-20"},
        stale_sources=(),
        recommended_severity=SEVERITY_OK,
        facts=ok_facts,
        allowed_transitions=(),
        fact_pack_hash="ok1234567890abcd",
    )
    _, ok_res = generate_deterministic_insight(ok_pack)
    assert ok_res.passed is True and ok_res.rendered is not None
    joined_ok = " ".join(c.template_text for c in ok_res.rendered.factor_candidates)
    assert "目標とのギャップ" not in joined_ok
    assert "ファネルの集客量または転換率に課題" not in joined_ok

    # 高#1-b: 募集初動で算出不可（status=suspended）の診断 Fact でギャップを断定しない
    susp_facts = (
        FactItem(**{**ok_facts[0].__dict__, "status": FACT_STATUS_SUSPENDED, "direction": None}),
        FactItem(**{**ok_facts[1].__dict__, "status": FACT_STATUS_SUSPENDED, "direction": None, "rendered_text": "着地見込み【推定】は算出不可"}),
    )
    susp_pack = FactPack(**{**ok_pack.__dict__, "facts": susp_facts})
    _, susp_res = generate_deterministic_insight(susp_pack)
    assert susp_res.passed is True and susp_res.rendered is not None
    joined_susp = " ".join(c.template_text for c in susp_res.rendered.factor_candidates)
    assert "目標とのギャップ" not in joined_susp
    assert "保留" in joined_susp

    # 高#2-a: 6講座同時遅延（Priority 1 が 18件）でも例外停止せず 18/18 (100%) 網羅する
    p1_18 = tuple(
        FactItem(
            fact_id=f"F{i:02d}",
            category=CATEGORY_PROGRESS if i % 3 == 1 else (CATEGORY_FORECAST if i % 3 == 2 else CATEGORY_FUNNEL),
            kind=KIND_DIAGNOSIS,
            term_id=f"T{(i - 1) // 3 + 1}-2026A",
            course_name=f"講座{(i - 1) // 3 + 1}",
            scope_label=f"講座{(i - 1) // 3 + 1}",
            metric_name="重要事象",
            metric_badge=BADGE_SHORT_ESTIMATE if i % 3 == 2 else BADGE_SHORT_REFERENCE,
            period_start="2026-06-01",
            period_end="2026-06-20",
            baseline_start=None,
            baseline_end=None,
            comparison_mode=COMPARISON_REFERENCE_CURVE,
            days_available=20,
            numeric_value=0.3,
            unit="pct",
            direction="below_target",
            is_estimate=(i % 3 == 2),
            non_ad_channel=False,
            priority=1,
            must_mention=True,
            rendered_text=f"講座{(i - 1) // 3 + 1}の重要事象【推定】{i}" if i % 3 == 2 else f"講座{(i - 1) // 3 + 1}の進捗遅れ{i}",
        )
        for i in range(1, 19)
    )
    pack_18 = FactPack(
        scope_type="overall",
        scope_key="__overall__",
        scope_title="全体ブリーフィング",
        reference_date="2026-06-20",
        source_max_dates={"applications": "2026-06-20"},
        stale_sources=(),
        recommended_severity=SEVERITY_DANGER,
        facts=p1_18,
        allowed_transitions=(),
        fact_pack_hash="p18_1234567890ab",
    )
    _, res_18 = generate_deterministic_insight(pack_18)
    assert res_18.passed is True
    assert res_18.priority1_must_total == 18
    assert res_18.priority1_must_hit == 18

    # 高#2-b: 枠上限（21件）超過の 25件でも RuntimeError にならず上位21件網羅＋警告
    p1_25 = p1_18 + tuple(
        FactItem(**{**p1_18[0].__dict__, "fact_id": f"F{i:02d}", "rendered_text": f"追加重要事象{i}"})
        for i in range(19, 26)
    )
    pack_25 = FactPack(**{**pack_18.__dict__, "facts": p1_25})
    _, res_25 = generate_deterministic_insight(pack_25)
    assert res_25.passed is True
    assert res_25.priority1_must_hit == 21
    assert any(w.code == "PARTIAL_PRIORITY1_OVERFLOW" for w in res_25.warnings)


def test_codex_pr35_regression_joint_transition_severity_override_empty_ids_and_jp_aliases() -> None:
    """高#3・高#4・中#6・中#7: 遷移同時充足・空fact_ids本文検査・severity上書き拒否・日本語チャネル/獲得単価検査。"""
    pack = _sample_fact_pack()

    # 高#3: X講座の着地予測(T03)に [Xのad_cpa(F04), Yのforecast(F06)] を別々に紐付けても拒否
    y_forecast = FactItem(
        **{
            **pack.facts[1].__dict__,
            "fact_id": "F06",
            "term_id": "Y-2026B",
            "course_name": "別講座Y",
            "scope_label": "別講座Y（Y-2026B）",
            "must_mention": False,
            "priority": 3,
        }
    )
    pack_xy = FactPack(**{**pack.__dict__, "facts": pack.facts + (y_forecast,)})
    p_split = _valid_payload()
    p_split["recommended_actions"][0] = {
        "transition_id": "T03",
        "reason_text": "着地予測画面で詳細を確認してください。",
        "fact_ids": ["F04", "F06"],
    }
    r_split = verify_insight_payload(pack_xy, p_split)
    assert r_split.passed is False
    assert any(e.code == "TRANSITION_CATEGORY_MISMATCH" for e in r_split.errors)

    # 高#4: fact_ids=[] でも本文の数値混入を漏れなく検知する
    p_empty_ids = _valid_payload()
    p_empty_ids["headline"] = {"text": "獲得単価が3000円増加しています。", "fact_ids": []}
    r_empty = verify_insight_payload(pack, p_empty_ids)
    codes_empty = {e.code for e in r_empty.errors}
    assert "EMPTY_FACT_IDS" in codes_empty
    assert "FREE_TEXT_NUMERIC" in codes_empty

    # 中#6: recommended_severity=ok の Pack に severity=danger を渡すと SEVERITY_MISMATCH で拒否
    ok_pack = FactPack(**{**pack.__dict__, "recommended_severity": SEVERITY_OK})
    p_up = _valid_payload()
    p_up["severity"] = SEVERITY_DANGER
    r_up = verify_insight_payload(ok_pack, p_up)
    assert r_up.passed is False
    assert any(e.code == "SEVERITY_MISMATCH" for e in r_up.errors)

    # 中#7: 日本語チャネル別名と「獲得単価」の検査
    p_jp_cpa = _valid_payload()
    p_jp_cpa["channel_highlights"][1]["text"] = "自然検索の獲得単価が高騰しています。"
    r_jp_cpa = verify_insight_payload(pack, p_jp_cpa)
    assert r_jp_cpa.passed is False
    assert any(e.code == "NON_AD_CHANNEL_CPA" for e in r_jp_cpa.errors)

    p_jp_ok = _valid_payload()
    p_jp_ok["channel_highlights"][1]["text"] = "自然検索は獲得単価対象外として流入推移を確認します。"
    assert verify_insight_payload(pack, p_jp_ok).passed is True

    p_jp_swap = _valid_payload()
    p_jp_swap["channel_highlights"][0]["text"] = "有料SNSの流入推移を確認します。"
    r_jp_swap = verify_insight_payload(pack, p_jp_swap)
    assert r_jp_swap.passed is False
    assert any(e.code == "CHANNEL_SWAP" for e in r_jp_swap.errors)

