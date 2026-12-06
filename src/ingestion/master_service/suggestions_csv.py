"""次期募集回の初期値サジェスト・最新マスタ CSV 出力・CSV 上書き差分検知。"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import io

import pandas as pd

from src.analytics.constants import DATASET_COURSE_MASTER
from src.ingestion.master_service.models import (
    CsvOverwriteDiff,
    MASTER_FIELD_ORDER,
    NextTermSuggestion,
    RE_COURSE_ID_NUM,
    RE_TERM_SEASON,
    RE_TERM_YEAR,
    compute_record_diffs,
)
from src.ingestion.validators import (
    REQUIRED_COLUMNS,
    _check_null_cells,
    validate_course_master_frame,
)


def suggest_next_course_id(master_df: pd.DataFrame) -> str:
    """新規講座登録向けに次の講座ID候補（例: C006）を提案する。"""
    if master_df.empty:
        return "C001"
    max_num = 0
    for cid in master_df["course_id"].astype(str):
        m = RE_COURSE_ID_NUM.match(cid.strip())
        if m:
            max_num = max(max_num, int(m.group(1)))
    return f"C{max_num + 1:03d}"


def _propose_next_term_id_and_name(
    latest_term_id: str,
    latest_term_name: str,
    existing_term_ids: set[str],
) -> tuple[str, str]:
    """直近の term_id / term_name から次期候補を生成し、既存重複を避ける。"""
    m_season = RE_TERM_SEASON.match(latest_term_id.strip())
    m_year = RE_TERM_YEAR.match(latest_term_id.strip())

    if m_season:
        prefix, year_s, season = m_season.group(1), int(m_season.group(2)), m_season.group(3)
        for _ in range(10):
            if season == "S":
                season = "A"
                cand_name = f"{year_s} Autumn"
            else:
                year_s += 1
                season = "S"
                cand_name = f"{year_s} Spring"
            cand_id = f"{prefix}-{year_s}{season}"
            if cand_id not in existing_term_ids:
                return cand_id, cand_name
    elif m_year:
        prefix, year_s = m_year.group(1), int(m_year.group(2))
        for _ in range(10):
            year_s += 1
            cand_id = f"{prefix}-{year_s}"
            cand_name = str(year_s)
            if cand_id not in existing_term_ids:
                return cand_id, cand_name

    seq = 2
    while True:
        cand_id = f"{latest_term_id}-R{seq}"
        if cand_id not in existing_term_ids:
            return cand_id, f"{latest_term_name} (次期{seq})"
        seq += 1


def suggest_next_term_defaults(
    master_df: pd.DataFrame,
    course_id: str,
) -> NextTermSuggestion | None:
    """既存講座の直近募集回から、次回募集回の初期値候補を安全に生成する。"""
    if master_df.empty:
        return None
    sub = master_df[master_df["course_id"] == course_id]
    if sub.empty:
        return None

    ordered = sub.sort_values(
        by=["recruitment_end", "term_id"], ascending=[False, False]
    ).reset_index(drop=True)
    latest = ordered.iloc[0]

    existing_ids = set(master_df["term_id"].astype(str))
    sug_tid, sug_tname = _propose_next_term_id_and_name(
        str(latest["term_id"]),
        str(latest["term_name"]),
        existing_ids,
    )

    latest_start = datetime.strptime(str(latest["recruitment_start"]), "%Y-%m-%d").date()
    latest_end = datetime.strptime(str(latest["recruitment_end"]), "%Y-%m-%d").date()
    latest_course_start = datetime.strptime(str(latest["course_start"]), "%Y-%m-%d").date()

    rec_span_days = max((latest_end - latest_start).days, 30)
    course_gap_days = max((latest_course_start - latest_end).days, 7)

    # 同一 LP の最大終了日以降に配置して初期状態での期間重複を避ける
    same_lp = master_df[master_df["landing_page"] == str(latest["landing_page"])]
    max_lp_end = max(
        datetime.strptime(str(d), "%Y-%m-%d").date()
        for d in same_lp["recruitment_end"].tolist()
    )
    base_next = max_lp_end + timedelta(days=15)
    next_month_year = base_next.year + (1 if base_next.month == 12 else 0)
    next_month = 1 if base_next.month == 12 else base_next.month + 1
    sug_start = date(next_month_year, next_month, 1)
    if sug_start <= max_lp_end:
        sug_start = max_lp_end + timedelta(days=1)
    sug_end = sug_start + timedelta(days=rec_span_days)
    sug_course_start = sug_end + timedelta(days=course_gap_days)

    return NextTermSuggestion(
        course_id=str(latest["course_id"]),
        course_name=str(latest["course_name"]),
        landing_page=str(latest["landing_page"]),
        suggested_term_id=sug_tid,
        suggested_term_name=sug_tname,
        suggested_recruitment_start=sug_start,
        suggested_recruitment_end=sug_end,
        suggested_course_start=sug_course_start,
        suggested_target_applications=int(latest["target_applications"]),
        suggested_ad_budget_jpy=int(latest["ad_budget_jpy"]),
        source_term_id=str(latest["term_id"]),
    )


def export_course_master_csv_bytes(master_df: pd.DataFrame) -> bytes:
    """現在の course_master を M-1 でそのまま再取込可能な UTF-8（BOM なし・LF）CSV バイト列で返す。"""
    cols = list(MASTER_FIELD_ORDER)
    if master_df.empty:
        export_df = pd.DataFrame(columns=cols)
    else:
        export_df = master_df[cols].sort_values(
            by=["course_id", "recruitment_start", "term_id"],
            ascending=[True, True, True],
        )
    buf = io.StringIO()
    export_df.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue().encode("utf-8")


def detect_master_csv_overwrite_diffs(
    raw_csv_df: pd.DataFrame,
    current_master_df: pd.DataFrame,
) -> list[CsvOverwriteDiff]:
    """course_master CSV を取り込む前に、DB 内の既存レコードと値が異なる募集回（上書き変更）を検知する。"""
    if raw_csv_df.empty or current_master_df.empty:
        return []
    req_cols = REQUIRED_COLUMNS[DATASET_COURSE_MASTER]
    if not set(req_cols).issubset(set(raw_csv_df.columns)):
        return []
    if _check_null_cells(raw_csv_df, req_cols):
        return []

    norm_df, errors, _ = validate_course_master_frame(raw_csv_df)
    if errors or norm_df.empty:
        return []

    current_by_tid = {
        str(r["term_id"]): r for r in current_master_df.to_dict(orient="records")
    }
    overwrite_diffs: list[CsvOverwriteDiff] = []
    for row in norm_df.to_dict(orient="records"):
        tid = str(row["term_id"])
        if tid not in current_by_tid:
            continue
        diffs = compute_record_diffs(current_by_tid[tid], row)
        if diffs:
            overwrite_diffs.append(
                CsvOverwriteDiff(
                    term_id=tid,
                    course_name=str(current_by_tid[tid]["course_name"]),
                    changed_fields=diffs,
                )
            )
    return overwrite_diffs
