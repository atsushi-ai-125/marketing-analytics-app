"""チャネル別ファネル比較テーブル（M-2 非重複列：未遷移数・構成比ギャップ・ベンチマーク比）構築。"""

from __future__ import annotations

import pandas as pd

from src.analytics.channel_metrics import safe_div
from src.analytics.constants import (
    FUNNEL_BENCHMARK_FLAT_THRESHOLD_PT,
    FUNNEL_MIN_BENCHMARK_DENOMINATOR,
)
from src.analytics.funnel.models import FunnelBenchmarkResult

_CHANNEL_FUNNEL_COLS = [
    "channel_group",
    "has_ga4_data",
    "sessions",
    "form_start",
    "application_submit",
    "untransitioned_lp",
    "untransitioned_form",
    "has_count_inversion",
    "sessions_share",
    "submit_share",
    "share_gap_pt",
    "form_start_rate",
    "submit_completion_rate",
    "channel_cvr",
    "bench_form_rate",
    "bench_form_diff_pt",
    "bench_form_level",
    "bench_submit_rate",
    "bench_submit_diff_pt",
    "bench_submit_level",
]


def _classify_benchmark_diff(
    diff_pt: float | None,
    cur_denom: int,
    bench_denom: int | None,
    has_benchmark: bool,
    min_denom: int = FUNNEL_MIN_BENCHMARK_DENOMINATOR,
    flat_threshold: float = FUNNEL_BENCHMARK_FLAT_THRESHOLD_PT,
) -> tuple[float | None, str]:
    """ベンチマーク差分（±pt）と水準ラベル（上昇 / 低下 / 同水準 / 母数不足 / —）を返す。"""
    if not has_benchmark or bench_denom is None:
        return None, "—"
    if cur_denom < min_denom or bench_denom < min_denom:
        return None, "母数不足"
    if diff_pt is None or pd.isna(diff_pt):
        return None, "—"
    # 浮動小数点誤差（例: 0.29 - 0.27 = 0.01999999999999999 < 0.02）を許容して厳密境界を保つ
    if abs(float(diff_pt)) + 1e-12 < flat_threshold:
        return float(diff_pt), "同水準"
    return float(diff_pt), ("上昇" if diff_pt > 0 else "低下")


def _build_missing_ga4_channel_row(ch: str) -> dict[str, object]:
    """GA4 行が欠損しているチャネル用の空行レコードを返す。"""
    return {
        "channel_group": ch,
        "has_ga4_data": False,
        "sessions": None,
        "form_start": None,
        "application_submit": None,
        "untransitioned_lp": None,
        "untransitioned_form": None,
        "has_count_inversion": False,
        "sessions_share": None,
        "submit_share": None,
        "share_gap_pt": None,
        "form_start_rate": None,
        "submit_completion_rate": None,
        "channel_cvr": None,
        "bench_form_rate": None,
        "bench_form_diff_pt": None,
        "bench_form_level": "—",
        "bench_submit_rate": None,
        "bench_submit_diff_pt": None,
        "bench_submit_level": "—",
    }


def _evaluate_channel_benchmark(
    b_info: dict[str, object] | None,
    f_rate: float | None,
    sub_rate: float | None,
    sessions: int,
    form_start: int,
    min_benchmark_denom: int,
    flat_threshold_pt: float,
) -> dict[str, object]:
    """単一チャネルに対するベンチマーク比 ±pt と水準ラベルを算出する。"""
    if b_info is None:
        return {
            "bench_form_rate": None,
            "bench_form_diff_pt": None,
            "bench_form_level": "—",
            "bench_submit_rate": None,
            "bench_submit_diff_pt": None,
            "bench_submit_level": "—",
        }
    b_f_rate = b_info["form_rate"]
    b_s_rate = b_info["submit_rate"]
    raw_f_diff = (
        (float(f_rate) - float(b_f_rate))
        if (f_rate is not None and b_f_rate is not None and not pd.isna(b_f_rate))
        else None
    )
    raw_s_diff = (
        (float(sub_rate) - float(b_s_rate))
        if (sub_rate is not None and b_s_rate is not None and not pd.isna(b_s_rate))
        else None
    )
    f_diff, f_lvl = _classify_benchmark_diff(
        raw_f_diff,
        cur_denom=sessions,
        bench_denom=int(b_info["sessions"]),
        has_benchmark=True,
        min_denom=min_benchmark_denom,
        flat_threshold=flat_threshold_pt,
    )
    s_diff, s_lvl = _classify_benchmark_diff(
        raw_s_diff,
        cur_denom=form_start,
        bench_denom=int(b_info["form_start"]),
        has_benchmark=True,
        min_denom=min_benchmark_denom,
        flat_threshold=flat_threshold_pt,
    )
    return {
        "bench_form_rate": b_f_rate,
        "bench_form_diff_pt": f_diff,
        "bench_form_level": f_lvl,
        "bench_submit_rate": b_s_rate,
        "bench_submit_diff_pt": s_diff,
        "bench_submit_level": s_lvl,
    }


def build_channel_funnel_table(
    channel_summary_df: pd.DataFrame,
    benchmark: FunnelBenchmarkResult | None = None,
    min_benchmark_denom: int = FUNNEL_MIN_BENCHMARK_DENOMINATOR,
    flat_threshold_pt: float = FUNNEL_BENCHMARK_FLAT_THRESHOLD_PT,
) -> pd.DataFrame:
    """R-1 チャネル別ファネル比較テーブルを構築する。

    M-2 と重複しない分析列（未遷移数・差分概算、セッション構成比 vs 本申込構成比ギャップ、
    過去ベンチマーク比 ±pt と同水準判定）を算出する。
    """
    if channel_summary_df.empty:
        return pd.DataFrame(columns=_CHANNEL_FUNNEL_COLS)

    df = channel_summary_df.copy()
    has_ga4_col = "has_ga4_data" in df.columns
    ga4_valid_df = df[df["has_ga4_data"].astype(bool)] if has_ga4_col else df
    tot_sessions = float(ga4_valid_df["sessions"].sum()) if not ga4_valid_df.empty else 0.0
    tot_submit = float(ga4_valid_df["application_submit"].sum()) if not ga4_valid_df.empty else 0.0

    has_bench = benchmark is not None and benchmark.mode != "none" and not benchmark.channel_rates_df.empty
    bench_map: dict[str, dict[str, object]] = {}
    if has_bench and benchmark is not None:
        for r in benchmark.channel_rates_df.itertuples(index=False):
            bench_map[str(r.channel_group)] = {
                "sessions": int(r.bench_sessions),
                "form_start": int(r.bench_form_start),
                "form_rate": r.bench_form_start_rate,
                "submit_rate": r.bench_submit_completion_rate,
            }

    rows: list[dict[str, object]] = []
    for r in df.itertuples(index=False):
        ch = str(r.channel_group)
        if not bool(getattr(r, "has_ga4_data", True)):
            rows.append(_build_missing_ga4_channel_row(ch))
            continue

        s = int(r.sessions)
        f = int(r.form_start)
        a = int(r.application_submit)
        un_lp = s - f
        un_form = f - a
        s_share = safe_div(s, tot_sessions)
        a_share = safe_div(a, tot_submit)
        share_gap = (a_share - s_share) if (a_share is not None and s_share is not None) else None

        f_rate = r.form_start_rate if not pd.isna(r.form_start_rate) else None
        sub_rate = r.submit_completion_rate if not pd.isna(r.submit_completion_rate) else None
        c_cvr = r.channel_cvr if not pd.isna(r.channel_cvr) else None

        bench_fields = _evaluate_channel_benchmark(
            bench_map.get(ch),
            f_rate,
            sub_rate,
            s,
            f,
            min_benchmark_denom,
            flat_threshold_pt,
        )
        rows.append(
            {
                "channel_group": ch,
                "has_ga4_data": True,
                "sessions": s,
                "form_start": f,
                "application_submit": a,
                "untransitioned_lp": un_lp,
                "untransitioned_form": un_form,
                "has_count_inversion": (un_lp < 0) or (un_form < 0),
                "sessions_share": s_share,
                "submit_share": a_share,
                "share_gap_pt": share_gap,
                "form_start_rate": f_rate,
                "submit_completion_rate": sub_rate,
                "channel_cvr": c_cvr,
                **bench_fields,
            }
        )

    out = pd.DataFrame(rows, columns=_CHANNEL_FUNNEL_COLS)
    out["_sort_sess"] = pd.to_numeric(out["sessions"], errors="coerce").fillna(-1.0)
    return (
        out.sort_values(
            by=["has_ga4_data", "_sort_sess", "channel_group"],
            ascending=[False, False, True],
        )
        .drop(columns=["_sort_sess"])
        .reset_index(drop=True)
    )
