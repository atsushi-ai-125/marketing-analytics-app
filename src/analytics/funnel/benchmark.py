"""ファネル分析（R-1）の静的ベンチマーク構築（前回募集回 / 完了済み全講座平均【参考値】）。"""

from __future__ import annotations

import pandas as pd

from src.analytics.channel_metrics import safe_div
from src.analytics.funnel.models import (
    FunnelBenchmarkResult,
    find_completed_terms,
    find_previous_term,
)

_EMPTY_BENCH_CH_COLS = [
    "channel_group",
    "bench_sessions",
    "bench_form_start",
    "bench_submit",
    "bench_form_start_rate",
    "bench_submit_completion_rate",
    "bench_channel_cvr",
]


def _empty_benchmark_result(
    label: str,
    prev_tid: str | None,
    prev_tname: str | None,
    is_cross: bool = False,
    source_term_ids: tuple[str, ...] = (),
) -> FunnelBenchmarkResult:
    """比較基準なし・GA4 未登録時の空ベンチマーク結果を返す。"""
    return FunnelBenchmarkResult(
        mode="none",
        label=label,
        is_reference_cross_course=is_cross,
        source_term_ids=source_term_ids,
        previous_term_id=prev_tid,
        previous_term_name=prev_tname,
        overall_sessions=0,
        overall_form_start=0,
        overall_submit=0,
        overall_form_start_rate=None,
        overall_submit_completion_rate=None,
        overall_cvr=None,
        channel_rates_df=pd.DataFrame(columns=_EMPTY_BENCH_CH_COLS),
    )


def _resolve_benchmark_targets(
    master_df: pd.DataFrame,
    term_id: str,
    reference_date: str,
    mode: str,
    prev_tid: str | None,
) -> tuple[str, tuple[str, ...], str, bool]:
    """ベンチマークモードを解決し、(resolved_mode, target_ids, label, is_cross) を返す。"""
    resolved_mode = mode
    if resolved_mode == "auto":
        resolved_mode = "previous_term" if prev_tid is not None else "none"
    elif resolved_mode == "previous_term" and prev_tid is None:
        resolved_mode = "none"

    if resolved_mode == "none":
        return "none", (), "比較基準なし", False
    if resolved_mode == "previous_term":
        assert prev_tid is not None
        return "previous_term", (prev_tid,), f"前回募集回（{prev_tid}）", False

    completed_df = find_completed_terms(
        master_df=master_df,
        reference_date=reference_date,
        exclude_term_id=term_id,
    )
    target_ids = tuple(str(t) for t in completed_df["term_id"])
    if not target_ids:
        return "none", (), "比較基準なし（完了済み他募集回なし）", False
    return (
        resolved_mode,
        target_ids,
        f"完了済み他募集回の合算平均（{len(target_ids)} 回）【参考値】",
        True,
    )


def build_funnel_benchmark(
    master_df: pd.DataFrame,
    term_channel_summaries_df: pd.DataFrame,
    term_id: str,
    reference_date: str,
    mode: str = "auto",
) -> FunnelBenchmarkResult:
    """静的ベンチマーク（前回募集回 または 完了済み全講座平均【参考値】）を構築する。

    mode:
      - "auto": 同一講座の前回募集回があれば "previous_term"、なければ "none"
      - "previous_term": 同一講座の前回募集回（無ければ "none"）
      - "completed_all": 完了済み募集回（対象回自身を除く）の合算【参考値】
      - "none": 比較基準なし
    """
    prev_row = find_previous_term(master_df, term_id)
    prev_tid = str(prev_row["term_id"]) if prev_row is not None else None
    prev_tname = str(prev_row["term_name"]) if prev_row is not None else None

    resolved_mode, target_ids, label, is_cross = _resolve_benchmark_targets(
        master_df, term_id, reference_date, mode, prev_tid
    )
    if resolved_mode == "none":
        return _empty_benchmark_result(label, prev_tid, prev_tname)

    sub = (
        term_channel_summaries_df[term_channel_summaries_df["term_id"].isin(target_ids)].copy()
        if not term_channel_summaries_df.empty
        else pd.DataFrame(
            columns=["term_id", "course_id", "channel_group", "sessions", "form_start", "application_submit"]
        )
    )
    if sub.empty:
        return _empty_benchmark_result(
            f"{label}（GA4 データ未登録）",
            prev_tid,
            prev_tname,
            is_cross=is_cross,
            source_term_ids=target_ids,
        )

    # 必ず合計同士で除算（募集回やチャネルの単純平均は禁止）
    ch_agg = (
        sub.groupby("channel_group", as_index=False)
        .agg(
            bench_sessions=("sessions", "sum"),
            bench_form_start=("form_start", "sum"),
            bench_submit=("application_submit", "sum"),
        )
        .sort_values("channel_group")
        .reset_index(drop=True)
    )
    ch_agg["bench_form_start_rate"] = [
        safe_div(f, s) for f, s in zip(ch_agg["bench_form_start"], ch_agg["bench_sessions"])
    ]
    ch_agg["bench_submit_completion_rate"] = [
        safe_div(a, f) for a, f in zip(ch_agg["bench_submit"], ch_agg["bench_form_start"])
    ]
    ch_agg["bench_channel_cvr"] = [
        safe_div(a, s) for a, s in zip(ch_agg["bench_submit"], ch_agg["bench_sessions"])
    ]

    tot_s = int(ch_agg["bench_sessions"].sum())
    tot_f = int(ch_agg["bench_form_start"].sum())
    tot_a = int(ch_agg["bench_submit"].sum())

    return FunnelBenchmarkResult(
        mode=resolved_mode,
        label=label,
        is_reference_cross_course=is_cross,
        source_term_ids=target_ids,
        previous_term_id=prev_tid,
        previous_term_name=prev_tname,
        overall_sessions=tot_s,
        overall_form_start=tot_f,
        overall_submit=tot_a,
        overall_form_start_rate=safe_div(tot_f, tot_s),
        overall_submit_completion_rate=safe_div(tot_a, tot_f),
        overall_cvr=safe_div(tot_a, tot_s),
        channel_rates_df=ch_agg,
    )
