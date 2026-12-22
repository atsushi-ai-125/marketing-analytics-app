"""Fact Pack 生成の共通ヘルパー（採番・重要度決定・ソース最新日解決・アラート変換）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.alerts.models import AlertEvent, SEVERITY_CRITICAL
from src.analytics.constants import (
    BADGE_ACTUAL,
    BADGE_ACTUAL_X_GA4,
    BADGE_AD_ACTUAL,
    BADGE_CPA_GA4,
    BADGE_CPA_PLATFORM,
    BADGE_ESTIMATE,
    BADGE_GA4,
    BADGE_REFERENCE_CURVE,
)
from src.db.repository import get_database_summary
from src.db.schema import get_read_transaction
from src.insights.models import (
    AllowedTransition,
    BADGE_SHORT_ACTUAL,
    BADGE_SHORT_ACTUAL_X_GA4,
    BADGE_SHORT_ESTIMATE,
    BADGE_SHORT_GA4,
    BADGE_SHORT_PLATFORM,
    BADGE_SHORT_REFERENCE,
    CATEGORY_ALERT,
    CATEGORY_DATA_QUALITY,
    COMPARISON_ALERT_RULE,
    COMPARISON_POINT_SNAPSHOT,
    FACT_STATUS_OK,
    FACT_STATUS_SUSPENDED,
    FactItem,
    FactPack,
    KIND_DIAGNOSIS,
    MAX_FACTS_PER_PACK,
    SEVERITY_DANGER,
    SEVERITY_INFO,
    SEVERITY_OK,
    SEVERITY_RANK,
    SEVERITY_WARNING,
    SOURCE_LABELS,
    compute_fact_pack_hash,
)

_BADGE_NORMALIZE_MAP: dict[str, str] = {
    BADGE_ACTUAL: BADGE_SHORT_ACTUAL,
    BADGE_AD_ACTUAL: BADGE_SHORT_ACTUAL,
    BADGE_GA4: BADGE_SHORT_GA4,
    BADGE_CPA_GA4: BADGE_SHORT_GA4,
    BADGE_CPA_PLATFORM: BADGE_SHORT_PLATFORM,
    BADGE_ACTUAL_X_GA4: BADGE_SHORT_ACTUAL_X_GA4,
    BADGE_REFERENCE_CURVE: BADGE_SHORT_REFERENCE,
    BADGE_ESTIMATE: BADGE_SHORT_ESTIMATE,
}


def normalize_metric_badge(raw_badge: str) -> str:
    """既存アラート等の長文バッジを FactItem の 6 区分へ正規化する。"""
    if raw_badge in (
        BADGE_SHORT_ACTUAL,
        BADGE_SHORT_GA4,
        BADGE_SHORT_PLATFORM,
        BADGE_SHORT_REFERENCE,
        BADGE_SHORT_ESTIMATE,
        BADGE_SHORT_ACTUAL_X_GA4,
    ):
        return raw_badge
    return _BADGE_NORMALIZE_MAP.get(raw_badge, BADGE_SHORT_ACTUAL)


def direction_from_delta(delta: float | None, flat_tol: float = 1e-9) -> str | None:
    """増減値から方向ラベル（up / down / flat）を返す。"""
    if delta is None:
        return None
    if delta > flat_tol:
        return "up"
    if delta < -flat_tol:
        return "down"
    return "flat"


def max_severity(*levels: str) -> str:
    """複数の重要度から最も強い重要度を返す。"""
    best = SEVERITY_INFO
    best_rank = -1
    for lv in levels:
        r = SEVERITY_RANK.get(lv, 0)
        if r > best_rank:
            best = lv
            best_rank = r
    return best


def clean_rendered_text(text: str, *, is_estimate: bool) -> str:
    """rendered_text を句点なしに正規化し、推定値ラベルの存在を保証する。"""
    cleaned = " ".join(text.strip().split()).rstrip("。.")
    if is_estimate and "【推定" not in cleaned:
        cleaned = f"{cleaned}【推定】"
    return cleaned


def make_fact(
    *,
    category: str,
    kind: str,
    term_id: str | None,
    course_name: str | None,
    scope_label: str,
    metric_name: str,
    metric_badge: str,
    period_start: str | None = None,
    period_end: str | None = None,
    baseline_start: str | None = None,
    baseline_end: str | None = None,
    comparison_mode: str = COMPARISON_POINT_SNAPSHOT,
    days_available: int | None = None,
    numeric_value: float | None = None,
    unit: str | None = None,
    direction: str | None = None,
    is_estimate: bool = False,
    non_ad_channel: bool = False,
    priority: int = 3,
    must_mention: bool = False,
    rendered_text: str,
    status: str = FACT_STATUS_OK,
    suspended_reason: str | None = None,
) -> FactItem:
    """正規化済みの FactItem（仮 ID 付き）を生成する。"""
    return FactItem(
        fact_id="",
        category=category,
        kind=kind,
        term_id=term_id,
        course_name=course_name,
        scope_label=scope_label,
        metric_name=metric_name,
        metric_badge=normalize_metric_badge(metric_badge),
        period_start=period_start,
        period_end=period_end,
        baseline_start=baseline_start,
        baseline_end=baseline_end,
        comparison_mode=comparison_mode,
        days_available=days_available,
        numeric_value=numeric_value,
        unit=unit,
        direction=direction,
        is_estimate=is_estimate,
        non_ad_channel=non_ad_channel,
        priority=int(priority),
        must_mention=bool(must_mention),
        rendered_text=clean_rendered_text(rendered_text, is_estimate=is_estimate),
        status=status,
        suspended_reason=suspended_reason,
    )


def alert_event_to_fact(ev: AlertEvent) -> FactItem:
    """O-1 AlertEvent を FactItem へ変換する。"""
    is_crit = ev.severity == SEVERITY_CRITICAL
    sev_label = "緊急アラート" if is_crit else "注意アラート"
    summary_body = ev.summary_text.strip().rstrip("。.")
    rendered = f"{ev.course_name}（{ev.term_id}）で{sev_label}を検知（{ev.scope_label}：{summary_body}）"
    return make_fact(
        category=CATEGORY_ALERT,
        kind=KIND_DIAGNOSIS,
        term_id=ev.term_id,
        course_name=ev.course_name,
        scope_label=f"{ev.term_id} / {ev.scope_label}",
        metric_name=ev.metric_name,
        metric_badge=ev.metric_badge,
        period_end=ev.reference_date,
        comparison_mode=COMPARISON_ALERT_RULE,
        numeric_value=ev.current_value,
        priority=1 if is_crit else 2,
        must_mention=True,
        rendered_text=rendered,
    )


def load_unacknowledged_alerts_up_to_date(
    db_path: Path | str,
    reference_date: str,
    *,
    term_id: str | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    """基準日以前の未確認アラート総数と未確認緊急（critical）履歴を fingerprint 重複排除で取得する。"""
    params: list[object] = [str(reference_date)]
    term_cond = ""
    if term_id is not None:
        term_cond = "AND term_id = ?"
        params.append(str(term_id))

    sql = f"""
        SELECT latest.fingerprint, latest.reference_date, latest.rule_id, latest.severity,
               latest.term_id, latest.course_name, latest.scope_label,
               latest.metric_name, latest.metric_badge, latest.current_value, latest.summary_text
        FROM (
            SELECT
                fingerprint, reference_date, rule_id, severity, term_id, course_name,
                scope_label, metric_name, metric_badge, current_value, summary_text, acknowledged,
                ROW_NUMBER() OVER (
                    PARTITION BY fingerprint
                    ORDER BY reference_date DESC, id DESC
                ) AS rn
            FROM alert_history
            WHERE delivery_status IN ('sent', 'previewed', 'recorded', 'failed', 'sending')
              AND reference_date <= ?
              {term_cond}
        ) AS latest
        WHERE latest.rn = 1
          AND latest.acknowledged = 0
        ORDER BY latest.reference_date DESC, latest.term_id ASC, latest.fingerprint ASC
    """
    with get_read_transaction(db_path) as conn:
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    critical_rows = [r for r in rows if str(r.get("severity")) == SEVERITY_CRITICAL]
    return len(rows), critical_rows


def unacknowledged_history_to_fact(rec: dict[str, Any]) -> FactItem:
    """過去の未確認緊急アラート履歴レコードを Priority 1 FactItem へ変換する。"""
    tid = str(rec["term_id"])
    cname = str(rec["course_name"])
    scope = str(rec["scope_label"])
    ref_d = str(rec["reference_date"])
    summary_body = str(rec["summary_text"]).strip().rstrip("。.")
    cur_val = rec.get("current_value")
    return make_fact(
        category=CATEGORY_ALERT,
        kind=KIND_DIAGNOSIS,
        term_id=tid,
        course_name=cname,
        scope_label=f"{tid} / {scope}",
        metric_name=f"未確認緊急アラート（{rec['metric_name']}）",
        metric_badge=str(rec.get("metric_badge") or BADGE_SHORT_ACTUAL),
        period_end=ref_d,
        comparison_mode=COMPARISON_ALERT_RULE,
        numeric_value=float(cur_val) if cur_val is not None else None,
        priority=1,
        must_mention=True,
        rendered_text=f"{cname}（{tid}）に未確認の緊急アラートが残存（{ref_d}・{scope}：{summary_body}）",
    )


def resolve_overall_source_max_dates(
    db_path: Path | str,
    reference_date: str,
) -> dict[str, str | None]:
    """基準日上限で全体データ源別最新日（applications / ga4 / ads）を取得する。"""
    db_summary = get_database_summary(db_path)
    raw = db_summary["source_max_dates"]
    assert isinstance(raw, dict)
    mapped: dict[str, str | None] = {
        "applications": str(raw["applications_daily"]) if raw.get("applications_daily") else None,
        "ga4": str(raw["ga4_daily"]) if raw.get("ga4_daily") else None,
        "ads": str(raw["ads_daily"]) if raw.get("ads_daily") else None,
    }
    if all(d is None or d <= reference_date for d in mapped.values()):
        return mapped

    # 過去基準日指定時のみ reference_date 上限付きで最新日を再取得する
    with get_read_transaction(db_path) as conn:
        app_row = conn.execute(
            """
            SELECT MAX(a.date)
            FROM course_master m
            CROSS JOIN applications_daily a
            WHERE a.term_id = m.term_id
              AND a.course_id = m.course_id
              AND a.date >= m.recruitment_start
              AND a.date <= m.recruitment_end
              AND a.date <= ?
            """,
            (reference_date,),
        ).fetchone()
        ga4_row = conn.execute(
            """
            SELECT MAX(g.date)
            FROM course_master m
            CROSS JOIN ga4_daily g
            WHERE g.landing_page = m.landing_page
              AND g.date >= m.recruitment_start
              AND g.date <= m.recruitment_end
              AND g.date <= ?
            """,
            (reference_date,),
        ).fetchone()
        ad_row = conn.execute(
            """
            SELECT MAX(d.date)
            FROM course_master m
            CROSS JOIN ads_daily d
            WHERE d.term_id = m.term_id
              AND d.course_id = m.course_id
              AND d.date >= m.recruitment_start
              AND d.date <= m.recruitment_end
              AND d.date <= ?
            """,
            (reference_date,),
        ).fetchone()
    return {
        "applications": str(app_row[0]) if app_row and app_row[0] else None,
        "ga4": str(ga4_row[0]) if ga4_row and ga4_row[0] else None,
        "ads": str(ad_row[0]) if ad_row and ad_row[0] else None,
    }


def detect_stale_sources(
    source_max_dates: dict[str, str | None],
    expected_end: str,
    *,
    expect_ads: bool = True,
) -> tuple[str, ...]:
    """期待終了日より古いまたは未取得のソース一覧を返す。"""
    stale: list[str] = []
    for key in ("applications", "ga4", "ads"):
        if key == "ads" and not expect_ads:
            continue
        val = source_max_dates.get(key)
        if val is None or str(val) < str(expected_end):
            stale.append(key)
    return tuple(stale)


def build_stale_source_facts(
    source_max_dates: dict[str, str | None],
    stale_sources: tuple[str, ...],
    expected_end: str,
    *,
    term_id: str | None,
    course_name: str | None,
    scope_label: str,
) -> list[FactItem]:
    """ソース別最新日ズレ・未取得の保留ファクトを生成する。"""
    facts: list[FactItem] = []
    for key in stale_sources:
        label = SOURCE_LABELS.get(key, key)
        src_max = source_max_dates.get(key)
        if src_max is None:
            reason = f"{label}が未取得のため直近判定・前週比を保留"
            rendered = f"{scope_label}の{label}は基準日 {expected_end} 時点で未取得のため直近比較を保留"
        else:
            reason = f"{label}の最新日（{src_max}）が基準日（{expected_end}）より古いため直近判定・前週比を保留"
            rendered = (
                f"{scope_label}の{label}最新日は {src_max} で基準日 {expected_end} より遅れており、"
                "当該ソース依存の直近比較を保留"
            )
        facts.append(
            make_fact(
                category=CATEGORY_DATA_QUALITY,
                kind=KIND_DIAGNOSIS,
                term_id=term_id,
                course_name=course_name,
                scope_label=scope_label,
                metric_name=f"{label}の最新日鮮度",
                metric_badge=BADGE_SHORT_ACTUAL if key != "ga4" else BADGE_SHORT_GA4,
                period_end=src_max,
                comparison_mode=COMPARISON_POINT_SNAPSHOT,
                priority=1,
                must_mention=True,
                rendered_text=rendered,
                status=FACT_STATUS_SUSPENDED,
                suspended_reason=reason,
            )
        )
    return facts


def finalize_fact_pack(
    *,
    scope_type: str,
    scope_key: str,
    scope_title: str,
    reference_date: str,
    source_max_dates: dict[str, str | None],
    stale_sources: tuple[str, ...],
    recommended_severity: str,
    raw_facts: list[FactItem],
    allowed_transitions: tuple[AllowedTransition, ...],
    metadata: dict[str, Any],
    max_facts: int = MAX_FACTS_PER_PACK,
) -> FactPack:
    """ファクトを優先順位順に安定ソート・件数制限・F01..採番し、決定ハッシュ付き FactPack を返す。"""
    indexed = list(enumerate(raw_facts))
    indexed.sort(key=lambda pair: (pair[1].priority, 0 if pair[1].must_mention else 1, pair[0]))
    selected = [item for _, item in indexed[:max_facts]]

    numbered: list[FactItem] = []
    for idx, f in enumerate(selected, start=1):
        numbered.append(
            FactItem(
                fact_id=f"F{idx:02d}",
                category=f.category,
                kind=f.kind,
                term_id=f.term_id,
                course_name=f.course_name,
                scope_label=f.scope_label,
                metric_name=f.metric_name,
                metric_badge=f.metric_badge,
                period_start=f.period_start,
                period_end=f.period_end,
                baseline_start=f.baseline_start,
                baseline_end=f.baseline_end,
                comparison_mode=f.comparison_mode,
                days_available=f.days_available,
                numeric_value=f.numeric_value,
                unit=f.unit,
                direction=f.direction,
                is_estimate=f.is_estimate,
                non_ad_channel=f.non_ad_channel,
                priority=f.priority,
                must_mention=f.must_mention,
                rendered_text=f.rendered_text,
                status=f.status,
                suspended_reason=f.suspended_reason,
            )
        )

    base = FactPack(
        scope_type=scope_type,
        scope_key=scope_key,
        scope_title=scope_title,
        reference_date=reference_date,
        source_max_dates=dict(source_max_dates),
        stale_sources=tuple(stale_sources),
        recommended_severity=recommended_severity,
        facts=tuple(numbered),
        allowed_transitions=allowed_transitions,
        metadata=dict(metadata),
        fact_pack_hash="",
    )
    pack_hash = compute_fact_pack_hash(base.to_prompt_dict())
    return FactPack(
        scope_type=base.scope_type,
        scope_key=base.scope_key,
        scope_title=base.scope_title,
        reference_date=base.reference_date,
        source_max_dates=base.source_max_dates,
        stale_sources=base.stale_sources,
        recommended_severity=base.recommended_severity,
        facts=base.facts,
        allowed_transitions=base.allowed_transitions,
        metadata=base.metadata,
        fact_pack_hash=pack_hash,
    )
