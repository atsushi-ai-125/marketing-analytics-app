"""O-2 決定論テンプレート要約（フォールバック兼ベースライン比較用）。

FactPack から構造分離スキーマ（emit_marketing_insight v2）準拠の要約を決定論的に組み立て、
必ず同一の verify_insight_payload() を通過させたうえで返す。
"""

from __future__ import annotations

from typing import Any

from src.analytics.constants import ALL_KNOWN_CHANNELS
from src.insights.models import (
    AllowedTransition,
    CATEGORY_AD_CPA,
    CATEGORY_ALERT,
    CATEGORY_CHANNEL_WOW,
    CATEGORY_COMPARISON,
    CATEGORY_DATA_QUALITY,
    CATEGORY_FORECAST,
    CATEGORY_FUNNEL,
    CATEGORY_PROGRESS,
    CLAIM_KIND_DIAGNOSIS,
    CLAIM_KIND_FACT,
    CLAIM_KIND_HYPOTHESIS,
    FACT_STATUS_SUSPENDED,
    FactItem,
    FactPack,
    KIND_DIAGNOSIS,
    KIND_HYPOTHESIS_HINT,
    PAGE_KEY_ALERTS,
    PAGE_KEY_COMPARISON,
    PAGE_KEY_DASHBOARD,
    PAGE_KEY_FORECAST,
    PAGE_KEY_FUNNEL,
    PAGE_KEY_IMPORT,
    SEVERITY_DANGER,
    SEVERITY_WARNING,
    VerificationResult,
)
from src.insights.verifier import PAGE_ALLOWED_CATEGORIES, verify_insight_payload

_FACTOR_CATEGORIES = (
    CATEGORY_ALERT,
    CATEGORY_FORECAST,
    CATEGORY_PROGRESS,
    CATEGORY_FUNNEL,
    CATEGORY_DATA_QUALITY,
    CATEGORY_COMPARISON,
)
_CHANNEL_CATEGORIES = (
    CATEGORY_AD_CPA,
    CATEGORY_CHANNEL_WOW,
    CATEGORY_FUNNEL,
    CATEGORY_COMPARISON,
)
_PAGE_TO_CATEGORIES: dict[str, tuple[str, ...]] = {
    PAGE_KEY_DASHBOARD: (CATEGORY_AD_CPA, CATEGORY_CHANNEL_WOW, CATEGORY_PROGRESS, CATEGORY_ALERT),
    PAGE_KEY_FUNNEL: (CATEGORY_FUNNEL, CATEGORY_CHANNEL_WOW, CATEGORY_PROGRESS, CATEGORY_ALERT),
    PAGE_KEY_FORECAST: (CATEGORY_FORECAST, CATEGORY_PROGRESS, CATEGORY_ALERT),
    PAGE_KEY_COMPARISON: (CATEGORY_COMPARISON, CATEGORY_PROGRESS, CATEGORY_FUNNEL),
    PAGE_KEY_ALERTS: (CATEGORY_ALERT, CATEGORY_PROGRESS, CATEGORY_FORECAST, CATEGORY_FUNNEL),
    PAGE_KEY_IMPORT: (CATEGORY_DATA_QUALITY,),
}
_PAGE_REASON_TEXTS: dict[str, str] = {
    PAGE_KEY_DASHBOARD: "チャネル別の流入量と広告効率の変化を詳しく確認するため、ダッシュボードを参照してください。",
    PAGE_KEY_FUNNEL: "集客量とフォーム転換のどこにボトルネックがあるか切り分けるため、ファネル分析を確認してください。",
    PAGE_KEY_FORECAST: "締切時点の着地見込みと目標差の推移を把握するため、着地予測画面を確認してください。",
    PAGE_KEY_COMPARISON: "前回募集や他講座ペースとの違いを把握するため、比較画面を確認してください。",
    PAGE_KEY_ALERTS: "検知されたアラートの詳細と未対応事項を確認するため、アラート一覧を参照してください。",
    PAGE_KEY_IMPORT: "欠損日やデータの取り込み状況を確認するため、データ管理画面を確認してください。",
}
_KNOWN_CHANNELS_CF = tuple(ch.casefold() for ch in ALL_KNOWN_CHANNELS)


def _is_individual_channel(fact: FactItem) -> bool:
    """講座全体集計ではなく個別チャネルのファクトかを判定する。"""
    if fact.non_ad_channel:
        return True
    label_cf = fact.scope_label.casefold()
    return any(ch in label_cf for ch in _KNOWN_CHANNELS_CF)


def _pick_headline_facts(fact_pack: FactPack) -> list[FactItem]:
    """結論に紐づける最優先ファクトを選定する（大量 P1 発生時は 3 件まで収容）。"""
    facts = fact_pack.facts
    p1_must = [f for f in facts if f.priority == 1 and f.must_mention]
    if p1_must:
        limit = 3 if len(p1_must) > 11 else 2
        return p1_must[:limit]
    must = [f for f in facts if f.must_mention]
    if must:
        return must[:2]
    # 重要事象がない完了回等では、軽微なデータ品質メモより進捗・最終実績を優先する
    for f in facts:
        if f.category == CATEGORY_PROGRESS:
            return [f]
    return [facts[0]]


def _headline_text(fact_pack: FactPack, hl_facts: list[FactItem]) -> str:
    """重要度・重要事象有無に応じた自然な 1 文見出しを返す。"""
    sev = fact_pack.recommended_severity
    has_any_must = any(f.must_mention for f in fact_pack.facts)
    if sev == SEVERITY_DANGER:
        return "進捗や着地見込みに優先度の高い課題が検知されており、早急な対応確認が必要です。"
    if sev == SEVERITY_WARNING or has_any_must:
        return "注目すべき変化や確認事項が検知されており、詳細状況の確認を推奨します。"
    if any(f.category == CATEGORY_PROGRESS for f in hl_facts):
        return "対象スコープの進捗・実績状況を確認できます。"
    return "対象スコープの最新状況を確認できます。"


def _factor_kind_and_text(group: list[FactItem]) -> tuple[str, str]:
    """要因グループの種別・status・direction に基づき誤診のない正確な要約文を返す。"""
    active = [f for f in group if f.status != FACT_STATUS_SUSPENDED]
    all_suspended = len(active) == 0

    if any(f.kind == KIND_DIAGNOSIS for f in group):
        if all_suspended:
            return CLAIM_KIND_DIAGNOSIS, "一部指標はデータ条件により算出または判定が保留となっています。"
        if any(f.category == CATEGORY_ALERT for f in active):
            return CLAIM_KIND_DIAGNOSIS, "監視ルール上で緊急・注意アラートが検知されています。"
        if any(f.category == CATEGORY_FORECAST and f.direction in ("below_target", "down") for f in active):
            return CLAIM_KIND_DIAGNOSIS, "着地見込みや必要集客量の面で目標とのギャップが診断されています。"
        if any(f.category == CATEGORY_FUNNEL and f.direction in ("below_target", "down") for f in active):
            return CLAIM_KIND_DIAGNOSIS, "ファネルの集客量または転換率に課題が診断されています。"
        if any(f.category == CATEGORY_PROGRESS and f.direction in ("below_target", "down") for f in active):
            return CLAIM_KIND_DIAGNOSIS, "参考基準に対して進捗の遅れが診断されています。"
        if all(
            f.direction == "above_target" and f.category in (CATEGORY_PROGRESS, CATEGORY_FORECAST, CATEGORY_FUNNEL)
            for f in active
        ):
            return CLAIM_KIND_DIAGNOSIS, "対象指標は目標・基準に対して順調な水準と診断されています。"
        return CLAIM_KIND_DIAGNOSIS, "主要指標の診断結果は以下のとおりです。"

    if all(f.kind == KIND_HYPOTHESIS_HINT for f in group):
        return CLAIM_KIND_HYPOTHESIS, "フォーム要因や流入質の変化が影響している可能性があるため、切り分け確認を推奨します。"

    if all_suspended:
        return CLAIM_KIND_FACT, "一部指標はデータ条件により比較または算出が保留となっています。"
    if any(f.category == CATEGORY_DATA_QUALITY for f in active):
        return CLAIM_KIND_FACT, "一部データに欠損または鮮度差があるため、確認時の前提として把握が必要です。"
    if any(f.category == CATEGORY_FUNNEL and f.direction in ("below_target", "down") for f in active):
        return CLAIM_KIND_FACT, "ファネルの転換率や集客水準に確認すべき変化が見られます。"
    return CLAIM_KIND_FACT, "主要指標の実績状況は以下のとおりです。"


def _pack_into_groups(
    items: list[FactItem],
    *,
    max_groups: int = 3,
    max_per_group: int = 3,
    respect_hypothesis_purity: bool = True,
) -> list[list[FactItem]]:
    """ファクト列を最大 max_groups 枠（各最大 max_per_group 件）へ収容する。"""
    groups: list[list[FactItem]] = []
    for f in items:
        if len(groups) < max_groups:
            groups.append([f])
            continue
        placed = False
        if respect_hypothesis_purity:
            for grp in groups:
                if len(grp) >= max_per_group:
                    continue
                is_hyp = f.kind == KIND_HYPOTHESIS_HINT
                grp_all_hyp = all(x.kind == KIND_HYPOTHESIS_HINT for x in grp)
                if is_hyp != grp_all_hyp:
                    continue
                grp.append(f)
                placed = True
                break
        if not placed:
            for grp in groups:
                if len(grp) < max_per_group:
                    grp.append(f)
                    break
    return groups


def _pick_factor_groups(facts: tuple[FactItem, ...], headline_ids: set[str]) -> list[list[FactItem]]:
    """要因候補（1〜3項目、各1〜3件）を選定し、未参照の Priority 1 を最優先収容する。"""
    p1_rem = [f for f in facts if f.priority == 1 and f.must_mention and f.fact_id not in headline_ids]
    other_must_rem = [
        f
        for f in facts
        if f.must_mention
        and f.priority != 1
        and f.fact_id not in headline_ids
        and f.category not in (CATEGORY_AD_CPA, CATEGORY_CHANNEL_WOW)
    ]
    normal_factors = [
        f
        for f in facts
        if not f.must_mention and f.category in _FACTOR_CATEGORIES and f.fact_id not in headline_ids
    ]

    # 最大 9 件まで Priority 1 -> その他 must_mention の順で優先収容
    priority_queue = (p1_rem + other_must_rem)[:9]
    groups = _pack_into_groups(priority_queue, max_groups=3, max_per_group=3, respect_hypothesis_purity=True)
    used = {f.fact_id for grp in groups for f in grp}

    for f in normal_factors:
        if len(groups) >= 3:
            break
        if f.fact_id not in used:
            groups.append([f])
            used.add(f.fact_id)

    if not groups:
        groups.append([facts[0]])
    return groups


def _pick_channel_groups(facts: tuple[FactItem, ...], exclude_ids: set[str]) -> list[list[FactItem]]:
    """注力チャネル・変化（1〜3項目、各1〜3件）を選定し、残り Priority 1 / must_mention も漏れなく収容する。"""
    p1_overflow = [f for f in facts if f.priority == 1 and f.must_mention and f.fact_id not in exclude_ids]
    other_must_overflow = [
        f for f in facts if f.must_mention and f.priority != 1 and f.fact_id not in exclude_ids
    ]

    # 未参照の必須事象が 4 件以上残る場合は最大 9 件まで 3 枠へ詰めて全網羅を優先
    must_queue = (p1_overflow + other_must_overflow)[:9]
    groups = _pack_into_groups(must_queue, max_groups=3, max_per_group=3, respect_hypothesis_purity=False)
    used = set(exclude_ids) | {f.fact_id for grp in groups for f in grp}

    def _append_single(item: FactItem) -> None:
        if len(groups) < 3 and item.fact_id not in used:
            groups.append([item])
            used.add(item.fact_id)

    # 個別チャネルの AD_CPA / CHANNEL_WOW を優先
    for f in facts:
        if f.category in (CATEGORY_AD_CPA, CATEGORY_CHANNEL_WOW) and _is_individual_channel(f):
            _append_single(f)
    for f in facts:
        if f.category in (CATEGORY_AD_CPA, CATEGORY_CHANNEL_WOW):
            _append_single(f)
    for f in facts:
        if f.category in _CHANNEL_CATEGORIES:
            _append_single(f)
    if not groups:
        for f in facts:
            if f.category in _CHANNEL_CATEGORIES:
                groups.append([f])
                break
    if not groups:
        groups.append([facts[0]])
    return groups


def _channel_group_text(group: list[FactItem]) -> str:
    """チャネル欄グループの構成に応じた安全で自然なコメントを返す。"""
    if any(f.non_ad_channel for f in group):
        return "非広告チャネルのためCPA対象外として、流入と転換の推移を確認します。"
    if any(f.priority == 1 and f.must_mention and f.category not in (CATEGORY_AD_CPA, CATEGORY_CHANNEL_WOW) for f in group):
        return "優先度の高い重要事象として、以下の状況もあわせて確認が必要です。"
    if any(f.category == CATEGORY_AD_CPA for f in group):
        return "有料チャネルの獲得単価および集客効率の変化を確認します。"
    if any(_is_individual_channel(f) for f in group):
        return "個別チャネルにおける直近の流入・転換の動きを確認します。"
    return "チャネル・集客全体の直近トレンドを確認します。"


def _matches_transition_term(tr: AllowedTransition, fact: FactItem) -> bool:
    return tr.term_id is None or fact.term_id is None or fact.term_id == tr.term_id


def _pick_fact_for_transition(
    tr: AllowedTransition,
    facts: tuple[FactItem, ...],
    preferred_unused: set[str],
) -> FactItem:
    """遷移候補に最も関連性の高い FactItem を（講座・許可カテゴリ同時充足＋優先順）で選定する。"""
    preferred_cats = _PAGE_TO_CATEGORIES.get(tr.page_key, ())
    allowed_cats = PAGE_ALLOWED_CATEGORIES.get(tr.page_key, frozenset())

    def _candidates(require_exact_term: bool, require_unused: bool) -> list[FactItem]:
        out: list[FactItem] = []
        for cat in preferred_cats:
            for f in facts:
                if f.category != cat:
                    continue
                if require_exact_term and tr.term_id is not None and f.term_id != tr.term_id:
                    continue
                if not require_exact_term and not _matches_transition_term(tr, f):
                    continue
                if require_unused and f.fact_id in preferred_unused:
                    continue
                out.append(f)
        return out

    # 1) 講座完全一致＋カテゴリ優先順（期間一致があれば最優先）
    for require_unused in (True, False):
        cands = _candidates(require_exact_term=True, require_unused=require_unused)
        if cands:
            if tr.start_date:
                period_hits = [f for f in cands if f.period_start == tr.start_date]
                if period_hits:
                    return period_hits[0]
            return cands[0]

    # 2) 講座互換（exact or None）＋許可カテゴリ同時充足
    for require_unused in (True, False):
        cands = _candidates(require_exact_term=False, require_unused=require_unused)
        if cands:
            return cands[0]

    for f in facts:
        if _matches_transition_term(tr, f) and (not allowed_cats or f.category in allowed_cats):
            return f

    # 3) 講座一致フォールバック
    if tr.term_id is not None:
        for f in facts:
            if f.term_id == tr.term_id:
                return f
    return facts[0]


def _select_transitions(
    fact_pack: FactPack,
    priority_facts: list[FactItem],
) -> list[AllowedTransition]:
    """重要事象との関連度が高い最大 2 件の許可遷移を選定する（同点時は元順序維持）。"""
    transitions = list(fact_pack.allowed_transitions)
    if len(transitions) <= 2:
        return transitions

    top_term_ids = {f.term_id for f in priority_facts if f.term_id is not None}
    top_cats = [f.category for f in priority_facts]

    def _score(idx_tr: tuple[int, AllowedTransition]) -> tuple[int, int]:
        idx, tr = idx_tr
        score = 0
        if tr.term_id is not None and tr.term_id in top_term_ids:
            score += 4
        pref_cats = _PAGE_TO_CATEGORIES.get(tr.page_key, ())
        for cat_rank, cat in enumerate(pref_cats):
            if cat in top_cats:
                score += max(3 - cat_rank, 1)
                break
        return (-score, idx)

    ranked = sorted(enumerate(transitions), key=_score)
    chosen: list[AllowedTransition] = []
    seen_pages: set[str] = set()
    for _, tr in ranked:
        if len(chosen) >= 2:
            break
        if tr.page_key not in seen_pages:
            chosen.append(tr)
            seen_pages.add(tr.page_key)
    for _, tr in ranked:
        if len(chosen) >= 2:
            break
        if tr not in chosen:
            chosen.append(tr)
    return chosen


def build_deterministic_payload(fact_pack: FactPack) -> dict[str, Any]:
    """FactPack から構造分離スキーマ準拠の決定論ペイロードを構築する。"""
    if not fact_pack.facts:
        raise ValueError("FactPack にファクトが 1 件も含まれていません。")

    facts = fact_pack.facts
    hl_facts = _pick_headline_facts(fact_pack)
    hl_ids = {f.fact_id for f in hl_facts}

    factor_groups = _pick_factor_groups(facts, hl_ids)
    used_ids = set(hl_ids)
    for grp in factor_groups:
        used_ids.update(f.fact_id for f in grp)

    channel_groups = _pick_channel_groups(facts, used_ids)

    priority_facts = list(hl_facts) + [f for grp in factor_groups for f in grp]
    chosen_transitions = _select_transitions(fact_pack, priority_facts)
    used_action_fids: set[str] = set()
    actions: list[dict[str, Any]] = []
    for tr in chosen_transitions:
        rel_fact = _pick_fact_for_transition(tr, facts, used_action_fids)
        used_action_fids.add(rel_fact.fact_id)
        reason = _PAGE_REASON_TEXTS.get(tr.page_key, "詳細状況を確認するため、対象画面を参照してください。")
        actions.append(
            {
                "transition_id": tr.transition_id,
                "reason_text": reason,
                "fact_ids": [rel_fact.fact_id],
            }
        )

    factor_items: list[dict[str, Any]] = []
    for grp in factor_groups:
        kind, text = _factor_kind_and_text(grp)
        factor_items.append(
            {
                "kind": kind,
                "text": text,
                "fact_ids": [f.fact_id for f in grp],
            }
        )

    return {
        "headline": {
            "text": _headline_text(fact_pack, hl_facts),
            "fact_ids": [f.fact_id for f in hl_facts],
        },
        "factor_candidates": factor_items,
        "channel_highlights": [
            {
                "text": _channel_group_text(grp),
                "fact_ids": [f.fact_id for f in grp],
            }
            for grp in channel_groups
        ],
        "recommended_actions": actions,
    }


def generate_deterministic_insight(fact_pack: FactPack) -> tuple[dict[str, Any], VerificationResult]:
    """決定論テンプレート要約を生成し、同一 Verifier を通過させた結果とあわせて返す。"""
    payload = build_deterministic_payload(fact_pack)
    verification = verify_insight_payload(fact_pack, payload)
    if not verification.passed:
        raise RuntimeError(
            "決定論テンプレート要約が Verifier 検証に失敗しました: "
            + verification.to_retry_feedback()
        )
    return payload, verification
