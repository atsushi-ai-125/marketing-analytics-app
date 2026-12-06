"""講座マスタ一覧の状態・ロック・削除保護判定および優先順一覧の構築。"""

from __future__ import annotations

import pandas as pd

from src.ingestion.master_service.models import (
    LIFECYCLE_ACTIVE,
    LIFECYCLE_COMPLETED,
    LIFECYCLE_SORT_ORDER,
    LIFECYCLE_UPCOMING,
    TermStatusInfo,
)


def _build_single_term_status(
    tid: str,
    rec_start: str,
    rec_end: str,
    act: dict[str, object],
    reference_date: str | None,
) -> tuple[TermStatusInfo, str]:
    """1 募集回の状態・実績紐づき・ロック／削除可否と一覧表示ラベルを算出する。"""
    apps_days = int(act.get("apps_days", 0) or 0)
    ads_days = int(act.get("ads_days", 0) or 0)
    ga4_days = int(act.get("ga4_days", 0) or 0)
    total_apps = int(act.get("total_applications", 0) or 0)
    raw_apps_rows = int(act.get("raw_apps_rows", 0) or 0)
    raw_ads_rows = int(act.get("raw_ads_rows", 0) or 0)

    actual_mins = [str(d) for d in (act.get("apps_min_date"), act.get("ads_min_date")) if d]
    actual_maxs = [str(d) for d in (act.get("apps_max_date"), act.get("ads_max_date")) if d]
    min_actual = min(actual_mins) if actual_mins else None
    max_actual = max(actual_maxs) if actual_maxs else None

    has_apps_or_ads = (
        (apps_days > 0)
        or (ads_days > 0)
        or (raw_apps_rows > 0)
        or (raw_ads_rows > 0)
    )
    has_ga4_in_period = ga4_days > 0
    has_any_actual_data = has_apps_or_ads or has_ga4_in_period

    if reference_date is None:
        lifecycle = LIFECYCLE_UPCOMING
    elif rec_end <= reference_date:
        lifecycle = LIFECYCLE_COMPLETED
    elif rec_start > reference_date:
        lifecycle = LIFECYCLE_UPCOMING
    else:
        lifecycle = LIFECYCLE_ACTIVE

    is_completed = lifecycle == LIFECYCLE_COMPLETED
    lock_course_and_lp = has_any_actual_data or is_completed

    if is_completed:
        can_delete = False
        delete_block_reason = "終了済みの募集回は、過去比較・基準カーブ保護のため削除できません。"
    elif has_apps_or_ads:
        can_delete = False
        if apps_days == 0 and ads_days == 0 and (raw_apps_rows > 0 or raw_ads_rows > 0):
            delete_block_reason = (
                f"この募集回ID（{tid}）に紐づく申込・広告実績行（申込 {raw_apps_rows} 行 / 広告 {raw_ads_rows} 行）が"
                "残存しているため削除できません。"
            )
        else:
            delete_block_reason = (
                f"申込実績（{apps_days} 日分）または広告実績（{ads_days} 日分）が紐づいているため削除できません。"
            )
    else:
        can_delete = True
        delete_block_reason = ""

    info = TermStatusInfo(
        term_id=tid,
        lifecycle_status=lifecycle,
        apps_days=apps_days,
        ads_days=ads_days,
        ga4_days=ga4_days,
        total_applications=total_apps,
        min_actual_date=min_actual,
        max_actual_date=max_actual,
        has_apps_or_ads=has_apps_or_ads,
        has_ga4_in_period=has_ga4_in_period,
        has_any_actual_data=has_any_actual_data,
        is_completed=is_completed,
        lock_course_and_lp=lock_course_and_lp,
        can_delete=can_delete,
        delete_block_reason=delete_block_reason,
    )
    if has_apps_or_ads:
        actual_label = f"実績あり（申込{apps_days}日 / 広告{ads_days}日）"
    elif has_ga4_in_period:
        actual_label = f"GA4のみ（{ga4_days}日）"
    else:
        actual_label = "未登録"
    return info, actual_label


def build_master_overview(
    master_df: pd.DataFrame,
    actuals_summary: dict[str, dict[str, object]],
    reference_date: str | None,
) -> tuple[pd.DataFrame, dict[str, TermStatusInfo]]:
    """一覧表示用 DataFrame（募集中→募集前→終了の優先順）と各回の状態・ロック情報を構築する。"""
    if master_df.empty:
        return master_df.copy(), {}

    status_map: dict[str, TermStatusInfo] = {}
    records: list[dict[str, object]] = []

    for r in master_df.itertuples(index=False):
        tid = str(r.term_id)
        rec_start = str(r.recruitment_start)
        rec_end = str(r.recruitment_end)
        info, actual_label = _build_single_term_status(
            tid=tid,
            rec_start=rec_start,
            rec_end=rec_end,
            act=actuals_summary.get(tid, {}),
            reference_date=reference_date,
        )
        status_map[tid] = info
        records.append(
            {
                "term_id": tid,
                "course_id": str(r.course_id),
                "course_name": str(r.course_name),
                "landing_page": str(r.landing_page),
                "term_name": str(r.term_name),
                "recruitment_start": rec_start,
                "recruitment_end": rec_end,
                "course_start": str(r.course_start),
                "target_applications": int(r.target_applications),
                "ad_budget_jpy": int(r.ad_budget_jpy),
                "lifecycle_status": info.lifecycle_status,
                "_sort_priority": LIFECYCLE_SORT_ORDER[info.lifecycle_status],
                "actual_data_label": actual_label,
                "has_any_actual_data": info.has_any_actual_data,
            }
        )

    overview_df = pd.DataFrame(records)
    overview_df = overview_df.sort_values(
        by=["_sort_priority", "recruitment_start", "term_id"],
        ascending=[True, False, True],
    ).reset_index(drop=True)
    return overview_df, status_map
